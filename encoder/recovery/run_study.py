"""Offline encoder experiments. The default stage checks inputs without training."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'baseline'))
from experiment import load_model, load_rows, predict, tokenize, seed_all
from artifact_contract import atomic_json, model_digest, rows_digest, file_digest
from study_core import candidate_masks, validate_splits, prediction_report, recovery_loss


def parse_args(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--source-study', default='clean_selection_ce_v1')
    parser.add_argument('--study', default='recovery_v2')
    parser.add_argument('--stage', choices=['check','controls','head','search','losses'], default='check')
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,73,101])
    parser.add_argument('--budgets', type=int, nargs='+', default=[100,1000])
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--accum', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=192)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--strength', type=float, default=.5)
    parser.add_argument('--temperature', type=float, default=2.)
    parser.add_argument('--save-final', action='store_true')
    parser.add_argument('--keep-milestone-state', action='store_true')
    args = parser.parse_args(arguments)
    if any(Path(v).name != v for v in [args.source_study,args.study]):
        parser.error('Study IDs must be folder names')
    if min(args.batch,args.accum,args.max_length,*args.budgets) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Invalid counts or duplicate seeds')
    if args.temperature <= 0 or args.strength < 0:
        parser.error('Invalid KD settings')
    args.budgets = sorted(set(args.budgets))
    return args


@contextlib.contextmanager
def study_lock(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.study.lock').open('a+b') as handle:
        if handle.tell()==0:handle.write(b'0');handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            handle.seek(0)
            if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def apply_mask(model, keep, scope):
    depth = len(model.roberta.encoder.layer)
    if not keep or keep != sorted(set(keep)) or min(keep)<0 or max(keep)>=depth:
        raise ValueError('Keep indices must be sorted, unique and in range')
    model.roberta.encoder.layer = torch.nn.ModuleList([model.roberta.encoder.layer[i] for i in keep])
    model.config.num_hidden_layers = len(keep)
    model.config.gr2_retained_original_layers = keep
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(scope == 'full' or name.startswith('classifier.'))
    if scope not in ('full','head'):
        raise ValueError('Unknown training scope')


def score_model(model, tokenizer, order, rows, args, output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'predictions.jsonl'
    logits, lengths, elapsed = predict(model,tokenizer,order,rows,args,args.device)
    predictions = []
    for row, z, length in zip(rows,logits,lengths):
        predictions.append(dict(id=row['id'],label=row['label'],prediction=int(z.argmax()),
            premise_group=hashlib.sha256(' '.join(row['premise'].lower().split()).encode()).hexdigest(),
            tokens=int(length),genre=row['genre'],logits=z.tolist()))
    temporary=path.with_suffix('.partial.jsonl')
    temporary.write_text(''.join(json.dumps(r)+'\n' for r in predictions),encoding='utf-8')
    temporary.replace(path)
    times=[]
    with torch.inference_mode():
        for index in range(15):
            if args.device=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            model(**tokenize(tokenizer,[rows[index % len(rows)]],args.max_length,args.device))
            if args.device=='cuda': torch.cuda.synchronize()
            if index>=5: times.append(1000*(time.perf_counter()-start))
    atomic_json(output/'metrics.json',dict(accuracy=float(np.mean(logits.argmax(-1)==[r['label'] for r in rows])),
        n=len(rows),parameters=sum(p.numel() for p in model.parameters()),seconds=elapsed,
        examples_per_second=len(rows)/elapsed,p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
        timing_scope='batch 1 tokenizer and FP32 forward; 5 warmups, 10 measured samples',split='selector_val',
        device=args.device,predictions_sha256=file_digest(path),memory_scope='CUDA peak since run reset, includes training and optimizer allocations',
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None))
    return predictions


def complete_predictions(folder):
    predictions=folder/'predictions.jsonl'
    metadata=folder/'metrics.json'
    if not predictions.is_file() or not metadata.is_file():return None
    saved=json.loads(metadata.read_text())
    if saved.get('predictions_sha256')!=file_digest(predictions):
        raise ValueError('Prediction content binding mismatch')
    return [json.loads(line) for line in predictions.read_text().splitlines()]


def rewind_training_log(path, step):
    if not path.exists():return
    original=path.read_text(encoding='utf-8')
    kept={}
    discarded=False
    for number,line in enumerate(original.splitlines()):
        try:row=json.loads(line)
        except ValueError:
            if number!=len(original.splitlines())-1:raise
            discarded=True
            continue
        if row['step']<=step:kept[row['step']]=row
        else:discarded=True
    if discarded:
        path.with_name(f'abandoned_attempt_{time.time_ns()}.jsonl').write_text(original,encoding='utf-8')
    path.write_text(''.join(json.dumps(kept[k])+'\n' for k in sorted(kept)),encoding='utf-8')


def optimizer_update(model, tok, order, fit, labels, weights, teacher, optimizer, scaler, args, seed, index, scope, objective):
    for attempt in range(8):
        model.train()
        if scope=='head':model.roberta.eval()
        torch.manual_seed(seed+index)
        rng=np.random.default_rng(seed+index)
        optimizer.zero_grad(set_to_none=True)
        loss_value=0.
        tokens=0
        for _ in range(args.accum):
            indices=rng.choice(len(fit),size=args.batch,replace=len(fit)<args.batch)
            inputs=tokenize(tok,[fit[i] for i in indices],args.max_length,args.device,fixed=True)
            with torch.autocast('cuda',dtype=torch.float16) if args.device=='cuda' else contextlib.nullcontext():
                logits=model(**inputs).logits[:,order].float()
                target=torch.tensor(teacher[indices],device=args.device) if teacher is not None else None
                loss,_=recovery_loss(logits,target,torch.tensor(labels[indices],device=args.device),
                    torch.tensor(weights[indices],device=args.device),objective,args.strength,args.temperature)
            scaler.scale(loss/args.accum).backward()
            loss_value+=float(loss.detach())/args.accum
            tokens+=int(inputs['attention_mask'].sum())
        scaler.unscale_(optimizer)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad) and not scaler.is_enabled():raise FloatingPointError('Nonfinite gradient')
        scale=scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale()>=scale:
            return loss_value,float(grad),tokens,attempt
    raise FloatingPointError('Gradient overflow persists after eight scale reductions')


def train_run(args, source, fit, selector, reference, weights, teacher, keep, scope, objective, seed, output):
    output.mkdir(parents=True,exist_ok=True)
    contract = dict(initializer=model_digest(source),fit=rows_digest(fit),selector=rows_digest(selector),
        reference_sha=hashlib.sha256(json.dumps(reference,sort_keys=True).encode()).hexdigest(),
        keep=keep,scope=scope,objective=objective,seed=seed,budgets=args.budgets,
        batch=args.batch,accum=args.accum,max_length=args.max_length,lr=args.lr,temperature=args.temperature,
        strength=args.strength,device=args.device,save_final=args.save_final,keep_milestone_state=args.keep_milestone_state,
        environment=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
        weights_sha=hashlib.sha256(weights.tobytes()).hexdigest(),
        teacher_sha=hashlib.sha256(teacher.tobytes()).hexdigest() if teacher is not None else None,
        code={p.name:file_digest(p) for p in [ROOT/'run_study.py',ROOT/'study_core.py',ROOT/'baseline'/'experiment.py',ROOT/'baseline'/'research_core.py']})
    lock=output/'contract.json'
    if lock.exists() and json.loads(lock.read_text()) != contract:
        raise ValueError('Run contract changed; use a new study name')
    atomic_json(lock,contract)
    if (output/'complete.json').exists():
        return
    seed_all(seed)
    model,tok,order,_=load_model(source,0,'suffix',args.device,checkpointing=args.device=='cuda')
    apply_mask(model,keep,scope)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=args.device=='cuda')
    step=0
    total_seconds=0.
    total_tokens=0
    resume=output/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['contract'] != contract: raise ValueError('Resume contract mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        step=state['step'];total_seconds=state['seconds'];total_tokens=state['tokens']
        if args.keep_milestone_state and step in args.budgets:
            archive=output/f'step_{step}.pt'
            temporary=archive.with_suffix('.partial.pt');torch.save(state,temporary);temporary.replace(archive)
        del state
    rewind_training_log(output/'training.jsonl',step)
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    if step==0:
        initial=score_model(model,tok,order,selector,args,output/'step_0')
        atomic_json(output/'step_0'/'paired.json',prediction_report(reference,initial))
    labels=np.array([r['label'] for r in fit])
    for target in args.budgets:
        if step>target:continue
        started=time.perf_counter()
        for index in range(step,target):
            loss_value,grad,tokens,retries=optimizer_update(model,tok,order,fit,labels,weights,teacher,
                optimizer,scaler,args,seed,index,scope,objective)
            total_tokens+=tokens
            step=index+1
            record=dict(step=step,loss=loss_value,grad_norm=grad,tokens_total=total_tokens,overflow_retries=retries)
            with (output/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
            if step%10==0:print(output.name,record,flush=True)
            if step%50==0 or step==target:
                seconds=total_seconds+time.perf_counter()-started
                state=dict(contract=contract,model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),step=step,seconds=seconds,tokens=total_tokens)
                temporary=resume.with_suffix('.partial.pt');torch.save(state,temporary);temporary.replace(resume)
                if args.keep_milestone_state and step==target:
                    archive=output/f'step_{step}.pt'
                    temporary=archive.with_suffix('.partial.pt');torch.save(state,temporary);temporary.replace(archive)
                del state
        total_seconds+=time.perf_counter()-started
        pred=score_model(model,tok,order,selector,args,output/f'step_{target}')
        atomic_json(output/f'step_{target}'/'paired.json',prediction_report(reference,pred))
    if args.save_final:
        model.save_pretrained(output/'model');tok.save_pretrained(output/'model')
    atomic_json(output/'complete.json',dict(step=step,training_seconds=total_seconds,tokens=total_tokens,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        official_test=False,abandoned_work='Count replayed work in training.jsonl separately from retained checkpoint lineage.'))
    del model,optimizer,scaler
    gc.collect()
    if args.device=='cuda':torch.cuda.empty_cache()


def main():
    stage_start=time.perf_counter()
    args=parse_args()
    torch.set_num_threads(4)
    project=args.project.resolve()
    source=project/'studies'/args.source_study
    model_path=source/'warmup_full'/'model'
    data=source/'data'
    for path in [source,model_path,data]:
        if not path.resolve().is_relative_to(project):raise ValueError('Input path leaves project')
    fit=load_rows(data,'fit');selector=load_rows(data,'selector_val')
    validate_splits(fit,selector)
    config=json.loads((model_path/'config.json').read_text())
    if config['num_hidden_layers']!=12:raise ValueError('Source must have 12 layers')
    if list(model_path.glob('*.index.json')):raise ValueError('Sharded checkpoints require an extended binding implementation')
    if not any((model_path/n).is_file() for n in ['model.safetensors','pytorch_model.bin']):raise FileNotFoundError('Source checkpoint weights missing')
    if not (model_path/'tokenizer_config.json').is_file():raise FileNotFoundError('Source tokenizer missing')
    provenance=json.loads((source/'warmup_full'/'run.json').read_text())
    completion=json.loads((source/'warmup_full'/'result.json').read_text())
    if completion['completed_steps']!=3000 or provenance['arguments']['objective']!='ce' or not provenance['arguments']['fresh_head'] or Path(provenance['arguments']['model']).name!='roberta-base':
        raise ValueError('Expected the clean 3,000-step CE warmup')
    if provenance['contract']['rows_sha256']!=rows_digest(fit):raise ValueError('Source warmup fit data differs')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    print(dict(stage=args.stage,fit=len(fit),selector=len(selector),device=args.device,candidates=candidate_masks()),flush=True)
    if args.stage=='check':return
    output=ROOT/'runs'/args.study
    output.mkdir(parents=True,exist_ok=True)
    init,tok,order,_=load_model(model_path,0,'suffix',args.device)
    reference_path=output/'reference'/'predictions.jsonl'
    signature=dict(source=model_digest(model_path),fit=rows_digest(fit),selector=rows_digest(selector),length=args.max_length)
    signature_file=output/'INPUTS.json'
    if signature_file.exists() and json.loads(signature_file.read_text()) != signature:raise ValueError('Study inputs changed')
    atomic_json(signature_file,signature)
    atomic_json(output/'SOURCE_PROVENANCE.json',dict(run=provenance,completion=completion))
    reference=complete_predictions(output/'reference')
    if reference is None:reference=score_model(init,tok,order,selector,args,output/'reference')
    lengths=[]
    for start in range(0,len(fit),256):
        batch=tokenize(tok,fit[start:start+256],args.max_length,'cpu')
        lengths.extend(batch['attention_mask'].sum(-1).tolist())
    keys=[(r['label'],int(length>64)) for r,length in zip(fit,lengths)]
    counts={key:keys.count(key) for key in set(keys)}
    weights=np.array([len(fit)/(len(counts)*counts[key]) for key in keys],dtype=np.float32)
    teacher=None
    if args.stage=='losses':
        cache=output/'teacher_fit.npz'
        if cache.exists() and (output/'teacher_cache.json').exists():
            teacher=np.load(cache)['logits']
            if teacher.shape!=(len(fit),3):raise ValueError('Teacher cache shape mismatch')
        else:
            teacher,_,scoring_time=predict(init,tok,order,fit,args,args.device)
            temporary=cache.with_suffix('.partial.npz');np.savez_compressed(temporary,logits=teacher);temporary.replace(cache)
            atomic_json(output/'teacher_cache.json',dict(seconds=scoring_time,rows_sha=rows_digest(fit),cache_sha=file_digest(cache)))
        metadata=json.loads((output/'teacher_cache.json').read_text())
        if metadata['cache_sha']!=file_digest(cache) or metadata['rows_sha']!=rows_digest(fit):raise ValueError('Teacher cache binding mismatch')
    del init
    gc.collect()
    if args.device=='cuda':torch.cuda.empty_cache()
    masks=candidate_masks()
    if args.stage in ('controls','head','losses'):masks={k:masks[k] for k in ('suffix','even')}
    if args.stage=='controls':masks={'full12':list(range(12)),**masks}
    scopes=['head'] if args.stage=='head' else ['full']
    objectives=['ce','group_ce','kd','gated_kd','retain'] if args.stage=='losses' else ['ce']
    for name,keep in masks.items():
        for scope in scopes:
            for objective in objectives:
                for seed in args.seeds:
                    # CE runs share contracts with controls/search even when launched from losses.
                    targets=teacher if objective in ('kd','gated_kd','retain') else None
                    run=output/f'{name}_{scope}_{objective}_s{seed}'
                    train_run(args,model_path,fit,selector,reference,weights,targets,keep,scope,objective,seed,run)
    print('Stage complete. Predictions and paired metrics are under '+str(output),flush=True)
    atomic_json(output/f'STAGE_{args.stage}_{time.time_ns()}.json',dict(stage=args.stage,
        invocation_wall_seconds=time.perf_counter()-stage_start,
        scope='includes validation, reference, cache, training, evaluation and saves in this invocation; resumed invocations recorded separately'))


if __name__=='__main__':
    options=parse_args()
    if options.stage=='check':main()
    else:
        with study_lock(ROOT/'runs'/options.study):main()
