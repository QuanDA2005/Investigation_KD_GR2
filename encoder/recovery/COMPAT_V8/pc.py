"""Offline GR2 pressure test. Place COMPAT_V8 directly inside the original V2 directory."""
from pathlib import Path
import os, sys, json, time, zipfile, argparse, shutil, hashlib
H=Path(__file__).resolve().parent
V=H.parent
OUT=H/'runs_v8'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(V))
import run_study as r
import numpy as np
SEEDS=(12042,14042,16042)
ARMS=[(12,'ce')]+[(d,o) for d in (8,6) for o in ('ce','kd','gated_kd')]
TEACHER='2eaf1f2dc26cb3e8d074e3fc6be950356e05ae72a4672bb2f8f0ae4a5ee43f8e'
def need(cond,reason):
    if not cond:raise ValueError(reason)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def inputs():
    args=r.parse_args(['--project',str(V.parent),'--stage','losses'])
    d=V/'runs'/'recovery_v2'
    src=V.parent/'studies'/'clean_selection_ce_v1'
    model=src/'warmup_full'/'model'
    fit,val=[r.load_rows(src/'data',split) for split in ('fit','selector_val')]
    r.validate_splits(fit,val)
    need((len(fit),len(val))==(40000,2000),'Unexpected data sizes')
    lock=read(H/'v2_lock.json')
    sig=dict(source=r.model_digest(model),fit=r.rows_digest(fit),selector=r.rows_digest(val),length=args.max_length)
    need(sig==lock['inputs']==read(d/'INPUTS.json'),'Checkpoint or data changed')
    ref=r.complete_predictions(d/'reference')
    need(ref and r.file_digest(d/'reference'/'predictions.jsonl')==lock['predictions']['reference/metrics.json'],'Changed reference')
    need([(x['id'],x['label']) for x in val]==[(x['id'],x['label']) for x in ref],'Selector order')
    meta=read(d/'teacher_cache.json')
    npz=d/'teacher_fit.npz'
    need(meta['cache_sha']==r.file_digest(npz) and meta['rows_sha']==sig['fit'],'Teacher order/cache mismatch')
    with np.load(npz,allow_pickle=False) as data:z=data['logits']
    need(z.shape==(40000,3) and hashlib.sha256(z.tobytes()).hexdigest()==TEACHER,'Not the original frozen teacher')
    code=[Path(__file__),H/'v2_lock.json',V/'run_study.py',V/'study_core.py',*(V/'baseline'/f for f in ('experiment.py','research_core.py','artifact_contract.py'))]
    old=read(d/'suffix_full_ce_s42'/'contract.json')
    need(all(r.file_digest(p)==old['code'][p.name] for p in code[2:-1]),'V2 code changed')
    need(all(getattr(args,k)==old[k] for k in ['max_length','budgets','batch','accum','lr','temperature','strength','device']),'V2 training settings changed')
    need(r.torch.cuda.is_available(),'CUDA unavailable')
    plan=dict(arms=ARMS,seeds=SEEDS,source=sig,teacher=TEACHER,code={p.name:r.file_digest(p) for p in code})
    print('CHECK OK',r.torch.cuda.get_device_name(0),'free GiB',round(shutil.disk_usage(H).free/2**30,1),flush=True)
    return args,model,fit,val,ref,z,plan
def report(folder,ref,final=1000):
    done=read(folder/'complete.json')
    need(done['step']==final and done['official_test'] is False,'Incomplete training')
    pred=r.complete_predictions(folder/f'step_{final}')
    stats=r.prediction_report(ref,pred)
    metrics=read(folder/f'step_{final}'/'metrics.json')
    n=stats['n'];l=stats['lost_original_correct'];g=stats['fixed_original_wrong']
    need(abs(stats['accuracy_delta']*n-g+l)<1e-6,'Accounting failure')
    return dict(accuracy_pp=100*stats['accuracy'],lost=l,fixed=g,nfr_pp=100*l/n,
                train_seconds=done['training_seconds'],peak_bytes=done['peak_cuda_bytes'],
                params=metrics['parameters'],p50_ms=metrics['p50_ms'])
def interaction(rows):
    # Effect of KD relative to CE at depth 6 minus same effect at 8. Positive NFR is worse.
    return {o:{key:(rows[f'6_{o}'][key]-rows['6_ce'][key])-(rows[f'8_{o}'][key]-rows['8_ce'][key])
               for key in ('accuracy_pp','nfr_pp')} for o in ('kd','gated_kd')}
def send(out,recs):
    dest=out.parent/f'COMPAT_SEND_{len(recs)}seeds_{time.time_ns()}.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(dict(split='exploratory selector only',by_seed=recs),indent=2))
        z.write(out/'plan.json','plan.json')
        z.write(H/'pc.py','pc.py')
        for seed in recs:
            for name in recs[seed]['runs']:
                folder=out/f'{name}_s{seed}'
                for p in folder.rglob('*'):
                    if p.is_file() and p.suffix in ('.json','.jsonl') and '.partial' not in p.name:
                        need(p.resolve().is_relative_to(out.resolve()),'Output link')
                        z.write(p,p.relative_to(out))
    with zipfile.ZipFile(dest) as z:need(z.testzip() is None,'Bad archive')
    print('SEND',dest,flush=True)
def main(mode):
    r.torch.set_num_threads(4)
    args,model,fit,val,ref,z,plan=inputs()
    if mode=='check':return
    with r.study_lock(OUT):
        p=OUT/'plan.json'
        if p.exists():need(read(p)==json.loads(json.dumps(plan)),'Plan changed, keep original files')
        else:r.atomic_json(p,plan)
        records={}
        for seed in SEEDS[:1] if mode=='pilot' else SEEDS:
            rows={}
            for depth,obj in ARMS:
                name=f'{depth}_{obj}'
                folder=OUT/f'{name}_s{seed}'
                if not (folder/'complete.json').exists():
                    need(shutil.disk_usage(H).free>4*2**30,'Less than 4 GiB free; resume after freeing space')
                r.train_run(args,model,fit,val,ref,np.ones(len(fit),dtype=np.float32),
                            None if obj=='ce' else z,list(range(depth)),'full',obj,seed,folder)
                rows[name]=report(folder,ref)
                print(seed,name,rows[name],flush=True)
            records[seed]=dict(runs=rows,interaction_pp=interaction(rows))
            send(OUT,records)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['check','pilot','all'])
    main(cli.parse_args().mode)
