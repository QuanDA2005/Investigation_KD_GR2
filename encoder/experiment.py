"""Real RoBERTa depth compression and controlled recovery experiments. No official test command."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'hf_cache')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig,AutoTokenizer,AutoModelForSequenceClassification
from research_core import CANONICAL,canonical_order,group_split,gold_margin,probabilities,js_divergence,select_subset,kd_loss,prune_layers
from artifact_contract import file_digest,rows_digest,model_digest,bind_cache,validate_cache,rewind_log,quarantine_incomplete


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def hardware():
    return dict(python=sys.version,torch=torch.__version__,cuda_available=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
                threads=torch.get_num_threads())


def load_rows(folder,split):
    path=folder/(split+'.jsonl')
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    if not rows:raise ValueError('Empty data split '+split)
    if any(r['split']!=split for r in rows):raise ValueError('Split metadata mismatch')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate sample IDs')
    return rows


def identity(rows):
    return hashlib.sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest()


def prepare(args):
    import pyarrow.parquet as pq
    directory=args.data_dir
    if directory.exists():raise FileExistsError('Data directory already exists; choose a new immutable directory')
    directory.mkdir(parents=True)
    all_rows=[];features=None
    for path in sorted((ROOT/'data').glob('mnli_train_*.parquet')):
        table=pq.read_table(path,columns=['premise','hypothesis','label','genre'])
        hf=json.loads(table.schema.metadata.get(b'huggingface',b'{}'))
        found=hf.get('info',{}).get('features',{}).get('label',{}).get('names')
        if found:features=found
        all_rows.extend(table.to_pylist())
    if not all_rows:raise ValueError('No MNLI train files')
    if features!=['entailment','neutral','contradiction']:
        raise ValueError(f'Unverified MNLI label order: {features}')
    mapping=[CANONICAL.index(name) for name in features]
    splits={name:[] for name in ['fit','selector_val','dev']};seen=set();duplicates=0
    for row in all_rows:
        premise=row['premise'];hypothesis=row['hypothesis'];label=int(row['label'])
        if label<0:continue
        sample_id=hashlib.sha256((premise+'\0'+hypothesis).encode()).hexdigest()
        if sample_id in seen:duplicates+=1;continue
        seen.add(sample_id);split=group_split(premise)
        splits[split].append(dict(id=sample_id,premise=premise,hypothesis=hypothesis,label=mapping[label],
            genre=row.get('genre','unknown'),split=split))
    limits=dict(fit=args.fit_size,selector_val=args.selector_size,dev=args.dev_size)
    counts={};premise_sets=[]
    for name,rows in splits.items():
        rows=sorted(rows,key=lambda r:hashlib.sha256(('sampling42'+r['id']).encode()).hexdigest())[:limits[name]]
        (directory/(name+'.jsonl')).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
        counts[name]=len(rows);premise_sets.append({' '.join(r['premise'].lower().split()) for r in rows})
    assert all(not premise_sets[i]&premise_sets[j] for i in range(3) for j in range(i))
    write_json(directory/'MANIFEST.json',dict(source='nyu-mll/multi_nli train only',canonical_labels=CANONICAL,
        counts=counts,duplicate_pairs_removed=duplicates,split='SHA256(normalized premise)%10',
        isolation='Recovery-stage isolation only for public SNLI/MNLI-trained checkpoint pilot; clean experiment must initialize from raw checkpoints.',
        official_validation_or_test_accessed=False))
    print(json.dumps(counts),flush=True)


def load_model(path,depth,rule,device,fresh=False,checkpointing=False):
    config=AutoConfig.from_pretrained(path,local_files_only=True)
    if fresh:
        config.num_labels=3;config.id2label=dict(enumerate(CANONICAL));config.label2id={n:i for i,n in enumerate(CANONICAL)}
    model=AutoModelForSequenceClassification.from_pretrained(path,config=config,local_files_only=True,ignore_mismatched_sizes=fresh)
    if fresh:model.classifier.apply(model._init_weights)
    order=canonical_order(model.config.id2label)
    keep=prune_layers(model,depth,rule) if depth else list(range(len(model.roberta.encoder.layer)))
    if checkpointing:model.gradient_checkpointing_enable()
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    return model.to(device),tokenizer,order,keep


def tokenize(tokenizer,rows,max_length,device,fixed=False):
    return tokenizer([r['premise'] for r in rows],[r['hypothesis'] for r in rows],padding='max_length' if fixed else True,truncation=True,
        max_length=max_length,return_tensors='pt').to(device)


def predict(model,tokenizer,order,rows,args,device):
    model.eval();logits=[];lengths=[];started=time.perf_counter()
    with torch.inference_mode():
        for start in range(0,len(rows),args.batch):
            inputs=tokenize(tokenizer,rows[start:start+args.batch],args.max_length,device)
            logits.append(model(**inputs).logits[:,order].float().cpu().numpy())
            lengths.extend(inputs['attention_mask'].sum(-1).cpu().tolist())
            if start%(args.batch*20)==0:print('predict',start,'/',len(rows),flush=True)
    if device=='cuda':torch.cuda.synchronize()
    return np.concatenate(logits),np.array(lengths),time.perf_counter()-started


def cache(args):
    wall_started=time.perf_counter()
    rows=load_rows(args.data_dir,args.split);device=args.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not visible; no silent CPU fallback')
    target=args.cache_dir/(args.name+'_'+args.split+'.npz')
    if target.exists():
        if target.with_suffix('.json').exists() and target.with_suffix('.binding.json').exists():
            raise FileExistsError('Completed cache already exists; use another directory/name')
        # Preserve interrupted artifacts; never overwrite an already completed cache.
        for file in [target,target.with_suffix('.json'),target.with_suffix('.binding.json')]:
            if file.exists():quarantine_incomplete(file,ROOT)
    model,tok,order,keep=load_model(args.model,args.depth,args.rule,device)
    values,lengths,elapsed=predict(model,tok,order,rows,args,device)
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.partial.npz')
    np.savez_compressed(temporary,logits=values,lengths=lengths,ids=np.array([r['id'] for r in rows]))
    temporary.replace(target)
    write_json(target.with_suffix('.json'),dict(model=str(args.model),data_dir=str(args.data_dir),ids_sha256=identity(rows),
        depth=len(keep),retained_layers=keep,canonical_order=order,parameters=sum(p.numel() for p in model.parameters()),
        elapsed_seconds=elapsed,cache_wall_seconds=time.perf_counter()-wall_started,
        timing_scope='elapsed_seconds is tokenization+forward; cache_wall_seconds also includes model/data loading and cache write',
        accuracy=float((values.argmax(-1)==np.array([r['label'] for r in rows])).mean()),
        split=args.split,max_length=args.max_length,hardware=hardware()))
    meta=json.loads(target.with_suffix('.json').read_text(encoding='utf-8'))
    bind_cache(target,meta,rows)  # Last write is the completion/content binding marker.


def read_cache(args,name,split,rows):
    path=args.cache_dir/(name+'_'+split+'.npz')
    with np.load(path,allow_pickle=False) as z:
        if z['ids'].tolist()!=[r['id'] for r in rows]:raise ValueError('Cache/data identity mismatch: '+str(path))
        meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if meta['max_length']!=args.max_length:raise ValueError('Cache max_length mismatch')
        source=Path(meta['model']).resolve()
        if not source.is_relative_to(ROOT):raise ValueError('Cache references model outside experiment root')
        validate_cache(path,meta,rows)
        return z['logits'].copy(),z['lengths'].copy()


def screen(args):
    rows=load_rows(args.data_dir,'fit');y=np.array([r['label'] for r in rows])
    base,length=read_cache(args,'full','fit',rows)
    teacher,_=read_cache(args,'teacher','fit',rows)
    records=[];per=[]
    for name in args.names:
        current,_=read_cache(args,name,'fit',rows)
        delta=gold_margin(base,y)-gold_margin(current,y);js=js_divergence(base,current)
        base_ok=base.argmax(-1)==y;now_ok=current.argmax(-1)==y;teacher_ok=teacher.argmax(-1)==y
        eligible=teacher_ok;k=min(args.select_size,int(eligible.sum()))
        scores=dict(random=np.random.default_rng(42).random(len(y)),hard=-gold_margin(current,y),
            dmu=(~now_ok).astype(float),js=js,damage=delta,unsigned=np.abs(delta))
        selections={key:select_subset(value,y,length,eligible,k,42) for key,value in scores.items()}
        info=dict(name=name,fit_examples=len(y),base_accuracy=float(base_ok.mean()),pruned_accuracy=float(now_ok.mean()),
            teacher_accuracy=float(teacher_ok.mean()),correct_to_wrong=int((base_ok&~now_ok).sum()),
            wrong_to_correct=int((~base_ok&now_ok).sum()),both_wrong=int((~base_ok&~now_ok).sum()),
            selected_k=k,selection={})
        for key,idx in selections.items():
            info['selection'][key]=dict(correct_to_wrong=int((base_ok&~now_ok)[idx].sum()),
                wrong_to_correct=int((~base_ok&now_ok)[idx].sum()),mean_signed_damage=float(delta[idx].mean()),
                overlap_with_damage=float(len(set(idx)&set(selections['damage']))/k),
                mean_truncated_tokens=float(length[idx].mean()))
        records.append(info)
        for i,r in enumerate(rows):per.append(dict(id=r['id'],name=name,label=int(y[i]),base_correct=bool(base_ok[i]),
            pruned_correct=bool(now_ok[i]),teacher_correct=bool(teacher_ok[i]),signed_damage=float(delta[i]),js=float(js[i]),tokens=int(length[i])))
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'screen.json',dict(scope='fit-only, observational before recovery; no causal recovery success claim',records=records))
    (args.output/'per_example.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in per),encoding='utf-8')
    print(json.dumps(records,indent=2),flush=True)


def training(args):
    wall_started=time.perf_counter()
    device=args.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not visible; no silent CPU fallback')
    if args.objective!='ce' and args.fresh_head:raise ValueError('Fresh classification head stage uses CE, then cache teacher')
    if (args.output/'result.json').exists():raise FileExistsError('Completed run is immutable; use a new output ID')
    if args.output.exists() and not args.resume and any(args.output.iterdir()):
        if (args.output/'result.json').exists():raise FileExistsError('Completed output already exists')
        quarantine_incomplete(args.output,ROOT)
    args.output.mkdir(parents=True,exist_ok=True)
    seed_all(args.seed);rows=load_rows(args.data_dir,'fit');y=np.array([r['label'] for r in rows]);teacher=None
    selected=np.arange(len(rows));difficulty=None
    if args.select_size or args.objective!='ce':
        teacher,length=read_cache(args,'teacher','fit',rows)
        base,_=read_cache(args,'full','fit',rows);current,_=read_cache(args,args.initial_cache,'fit',rows)
        reference_meta=json.loads((args.cache_dir/(args.initial_cache+'_fit.json')).read_text(encoding='utf-8'))
        current_depth=args.depth or AutoConfig.from_pretrained(args.model,local_files_only=True).num_hidden_layers
        if not args.continuation_reference and reference_meta['depth']!=current_depth:raise ValueError('Selection cache depth differs from trained model')
        binding=json.loads((args.cache_dir/(args.initial_cache+'_fit.binding.json')).read_text(encoding='utf-8'))
        initializer=model_digest(args.model)
        names={'full',args.initial_cache}|({'d6','d8'} if args.objective=='rmc' else set())
        for name in names:
            content=json.loads((args.cache_dir/(name+'_fit.binding.json')).read_text(encoding='utf-8'))
            if content['model_files_sha256']!=initializer:raise ValueError('Pruning family cache and student initializer differ: '+name)
        source_depth=AutoConfig.from_pretrained(args.model,local_files_only=True).num_hidden_layers
        full_meta=json.loads((args.cache_dir/'full_fit.json').read_text(encoding='utf-8'))
        if full_meta['retained_layers']!=list(range(source_depth)):raise ValueError('Full reference cache is not the complete initializer')
        if args.depth and reference_meta['retained_layers']!=([int(v) for v in np.linspace(0,source_depth-1,args.depth).round()] if args.rule=='even' else list(range(args.depth))):
            raise ValueError('Selection cache pruning rule differs from trained model')
        if args.select_size:
            scores=dict(random=np.random.default_rng(args.seed).random(len(y)),hard=-gold_margin(current,y),
                dmu=(current.argmax(-1)!=y).astype(float),js=js_divergence(base,current),
                damage=gold_margin(base,y)-gold_margin(current,y),unsigned=np.abs(gold_margin(base,y)-gold_margin(current,y)))
            eligible=(teacher.argmax(-1)==y) if not args.allow_wrong_teacher else np.ones(len(y),bool)
            selected=select_subset(scores[args.selection],y,length,eligible,args.select_size,args.seed)
        if args.objective=='rmc':
            losses=[]
            for name in ['full','d6','d8']:
                z,_=read_cache(args,name,'fit',rows);losses.append(-np.log(np.maximum(probabilities(z)[np.arange(len(y)),y],1e-30)))
            var=np.var(losses,axis=0);difficulty=.5+.5*(var-var.min())/max(var.max()-var.min(),1e-12)
    model,tok,order,keep=load_model(args.model,args.depth,args.rule,device,args.fresh_head,args.checkpointing)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda' and args.amp)
    global_step=0;resume_file=args.output/'resume.pt'
    if args.resume:
        saved=torch.load(resume_file,map_location='cpu',weights_only=False)
        expected=resume_contract(args,rows,selected)
        if saved['contract']!=expected:raise ValueError('Resume settings/data differ')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        global_step=saved['step']
        if args.steps<global_step:raise ValueError('Requested target steps precede resume checkpoint')
        prior_seconds=saved.get('training_seconds_total',0.);prior_tokens=saved.get('training_tokens_total',0)
        prior_probe=saved.get('encoder_probe_initial');prior_gradient=saved.get('encoder_probe_gradient_norm')
        del saved;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        rewind_log(args.output/'training.jsonl',global_step)
    else:
        expected=resume_contract(args,rows,selected)
        prior_seconds=0.;prior_tokens=0
        prior_probe=None;prior_gradient=None
    write_json(args.output/'run.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        contract=expected,hardware=hardware(),retained_layers=keep,parameters=sum(p.numel() for p in model.parameters()),
        selected_examples=len(selected),fit_examples=len(rows),selection_teacher_gate=not args.allow_wrong_teacher if args.select_size else False,
        official_test=False,scope='real encoder training; source checkpoint upstream contamination tracked separately in model/source manifests'))
    write_json(args.output/'selected_ids.json',[rows[i]['id'] for i in selected])
    probe=model.roberta.encoder.layer[0].attention.self.query.weight
    before=prior_probe if prior_probe is not None else probe.detach().float().cpu().clone()
    gradient_norm=prior_gradient
    optimizer.zero_grad(set_to_none=True);started=time.perf_counter();total_tokens=0;log_path=args.output/'training.jsonl'
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    for step in range(global_step,args.steps):
        model.train();ce_total=0.;kd_total=0.;active_total=0.;step_tokens=0
        # Step-indexed sampling makes a resumed run reconstruct the same future batches/dropout RNG.
        torch.manual_seed(args.seed+step)
        rng=np.random.default_rng(args.seed+step)
        for micro in range(args.accum):
            idx=rng.choice(selected,size=args.batch,replace=len(selected)<args.batch)
            inputs=tokenize(tok,[rows[i] for i in idx],args.max_length,device,fixed=True)
            labels=torch.tensor(y[idx],device=device)
            context=torch.autocast('cuda',dtype=torch.float16) if device=='cuda' and args.amp else contextlib.nullcontext()
            with context:
                logits=model(**inputs).logits[:,order].float();ce=F.cross_entropy(logits,labels)
                kl=torch.zeros_like(labels,dtype=torch.float32)
                if args.objective!='ce':
                    t=torch.tensor(teacher[idx],device=device)
                    if difficulty is not None:t=t*torch.tensor(difficulty[idx],device=device,dtype=t.dtype)[:,None]
                    kl=kd_loss(logits,t,args.temperature)
                    if args.objective=='gated':
                        pt=F.softmax(t,dim=-1);ps=F.softmax(logits.detach(),dim=-1)
                        gate=(t.argmax(-1)==labels)|(pt.gather(1,labels[:,None]).squeeze(1)>ps.gather(1,labels[:,None]).squeeze(1))
                        kl=kl*gate;active_total+=float(gate.float().mean())
                    else:active_total+=1.
                loss=ce if args.objective=='ce' else (1-args.alpha)*ce+args.alpha*kl.mean()
            scaler.scale(loss/args.accum).backward()
            ce_total+=ce.item()/args.accum;kd_total+=kl.mean().item()/args.accum
            step_tokens+=int(inputs['attention_mask'].sum().item())
        scaler.unscale_(optimizer)
        if gradient_norm is None:gradient_norm=float(probe.grad.detach().float().norm().item()) if probe.grad is not None else 0.
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
        total_tokens+=step_tokens
        rec=dict(step=step+1,ce=ce_total,kd=kd_total,kd_active_fraction=active_total/args.accum,
            grad_norm=float(grad),tokens=step_tokens,padded_tokens=args.batch*args.accum*args.max_length,
            elapsed_seconds=time.perf_counter()-started)
        with log_path.open('a',encoding='utf-8') as f:f.write(json.dumps(rec)+'\n')
        if step%10==0 or step+1==args.steps:print(json.dumps(rec),flush=True)
        if args.checkpoint_every and (step+1)%args.checkpoint_every==0:
            temporary=resume_file.with_suffix('.partial.pt')
            torch.save(dict(step=step+1,contract=expected,model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                training_seconds_total=prior_seconds+time.perf_counter()-started,training_tokens_total=prior_tokens+total_tokens,
                encoder_probe_initial=before,encoder_probe_gradient_norm=gradient_norm),temporary)
            temporary.replace(resume_file)
    elapsed=time.perf_counter()-started
    delta=float((probe.detach().float().cpu()-before).norm().item())
    if args.steps>global_step and (gradient_norm is None or gradient_norm<=0 or delta<=0):raise RuntimeError('Backbone did not receive an effective update')
    result=dict(completed_steps=args.steps,encoder_probe_gradient_norm=gradient_norm,encoder_probe_weight_delta_l2=delta,
        training_seconds_this_invocation=elapsed,training_tokens_this_invocation=total_tokens,
        training_seconds_total=prior_seconds+elapsed,training_tokens_total=prior_tokens+total_tokens,resumed_from_step=global_step,
        abandoned_work_note='Uncheckpointed replayed work remains in abandoned_attempt files; cumulative counters describe retained checkpoint lineage, not failed attempts.',
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
        inference_evaluation='unrun',heldout_claim=False)
    if args.save_model:
        model.save_pretrained(args.output/'model',safe_serialization=True);tok.save_pretrained(args.output/'model')
        result['checkpoint_bytes']=sum(p.stat().st_size for p in (args.output/'model').rglob('*') if p.is_file())
    result['total_wall_seconds_this_invocation']=time.perf_counter()-wall_started
    result['timing_scope']='training_seconds excludes load/selection/save; total_wall includes them; scoring costs are in cache manifests'
    write_json(args.output/'result.json',result);print(json.dumps(result,indent=2),flush=True)


def resume_contract(args,rows,selected):
    keys=['seed','objective','selection','depth','rule','lr','batch','accum','max_length','temperature','alpha',
          'allow_wrong_teacher','amp','checkpointing','fresh_head','initial_cache','continuation_reference']
    caches={}
    if args.select_size or args.objective!='ce':
        names={'teacher','full',args.initial_cache}|({'d6','d8'} if args.objective=='rmc' else set())
        caches={name:file_digest(args.cache_dir/(name+'_fit.npz')) for name in sorted(names)}
    return dict(settings={key:getattr(args,key) for key in keys},ids_sha256=identity(rows),rows_sha256=rows_digest(rows),
                model=str(args.model),model_files_sha256=model_digest(args.model),cache_sha256=caches,
                selected_ids_sha256=hashlib.sha256(selected.tobytes()).hexdigest())


def evaluate(args):
    if args.split=='fit':raise ValueError('Use cache/screen for fit; evaluation reports selector_val/dev only')
    rows=load_rows(args.data_dir,args.split)
    model,tok,order,keep=load_model(args.model,args.depth,args.rule,args.device)
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    z,length,elapsed=predict(model,tok,order,rows,args,args.device);y=np.array([r['label'] for r in rows]);ok=z.argmax(-1)==y
    # Actual batch-1 end-to-end tokenize+forward timings, separate from total throughput.
    times=[];model.eval()
    with torch.inference_mode():
        for j in range(30):
            if args.device=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();model(**tokenize(tok,[rows[j%len(rows)]],args.max_length,args.device))
            if args.device=='cuda':torch.cuda.synchronize()
            if j>=5:times.append(time.perf_counter()-start)
    if args.output.exists():
        if (args.output/'metrics.json').exists() and (args.output/'predictions.jsonl').exists():raise FileExistsError('Completed evaluation already exists')
        quarantine_incomplete(args.output,ROOT)
    args.output.mkdir(parents=True)
    result=dict(split=args.split,examples=len(rows),accuracy=float(ok.mean()),parameters=sum(p.numel() for p in model.parameters()),
        predictions_seconds=elapsed,examples_per_second=len(rows)/elapsed,batch1_tokenize_forward_p50_ms=float(np.percentile(times,50)*1000),
        batch1_tokenize_forward_p95_ms=float(np.percentile(times,95)*1000),hardware=hardware(),official_test=False,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        cpu_peak_ram_bytes=None,cpu_peak_ram_note='Not measured; do not substitute model/checkpoint bytes for RAM.')
    overlap=np.array([len(set(r['premise'].lower().split())&set(r['hypothesis'].lower().split()))/
        max(len(set(r['hypothesis'].lower().split())),1) for r in rows])
    masks={f'label_{name}':y==i for i,name in enumerate(CANONICAL)}
    masks.update(tokens_le64=length<=64,tokens_gt64=length>64,lexical_overlap_ge80=overlap>=.8,lexical_overlap_lt80=overlap<.8)
    for genre in sorted({r['genre'] for r in rows}):masks['genre_'+genre]=np.array([r['genre']==genre for r in rows])
    result['slices']={name:dict(n=int(mask.sum()),accuracy=float(ok[mask].mean()) if mask.any() else None) for name,mask in masks.items()}
    (args.output/'predictions.jsonl').write_text(''.join(json.dumps(dict(id=r['id'],premise_group=hashlib.sha256(' '.join(r['premise'].lower().split()).encode()).hexdigest(),
        label=int(y[i]),prediction=int(z[i].argmax()),correct=bool(ok[i]),logits=z[i].tolist(),tokens=int(length[i]),
        genre=r['genre'],lexical_overlap=float(overlap[i])))+'\n' for i,r in enumerate(rows)),encoding='utf-8')
    write_json(args.output/'metrics.json',result)  # Completion marker after predictions.
    print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','cache','screen','train','evaluate'])
    p.add_argument('--data-dir',type=Path,default=ROOT/'prepared');p.add_argument('--cache-dir',type=Path,default=ROOT/'cache')
    p.add_argument('--model',type=Path,default=ROOT/'models/nli-roberta-base');p.add_argument('--output',type=Path,default=ROOT/'runs/run')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--max-length',type=int,default=192)
    p.add_argument('--depth',type=int,default=0);p.add_argument('--rule',choices=['suffix','even'],default='suffix')
    p.add_argument('--split',choices=['fit','selector_val','dev'],default='fit');p.add_argument('--name',default='full')
    p.add_argument('--names',nargs='+',default=['d6','d8']);p.add_argument('--fit-size',type=int,default=20000)
    p.add_argument('--selector-size',type=int,default=2000);p.add_argument('--dev-size',type=int,default=2000)
    p.add_argument('--select-size',type=int,default=0);p.add_argument('--selection',choices=['random','hard','dmu','js','damage','unsigned'],default='random')
    p.add_argument('--initial-cache',default='d6');p.add_argument('--allow-wrong-teacher',action='store_true')
    p.add_argument('--objective',choices=['ce','kd','gated','rmc'],default='ce');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--accum',type=int,default=4);p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--temperature',type=float,default=2.);p.add_argument('--alpha',type=float,default=.5)
    p.add_argument('--amp',action='store_true');p.add_argument('--checkpointing',action='store_true');p.add_argument('--fresh-head',action='store_true')
    p.add_argument('--save-model',action='store_true');p.add_argument('--checkpoint-every',type=int,default=0);p.add_argument('--resume',action='store_true')
    p.add_argument('--continuation-reference',action='store_true')
    args=p.parse_args()
    if args.command=='screen' and args.select_size==0:p.error('screen requires --select-size')
    for path in [args.data_dir,args.cache_dir,args.model,args.output]:
        if not path.resolve().is_relative_to(ROOT):p.error('All experiment paths must stay inside this experiment folder')
    torch.set_num_threads(args.threads);seed_all(args.seed)
    {'prepare':prepare,'cache':cache,'screen':screen,'train':training,'evaluate':evaluate}[args.command](args)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
