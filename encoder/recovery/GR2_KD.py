"""GR2 v2 add-on. Put beside run_study.py. Uses the original trainer unchanged."""
import argparse, gc, hashlib, json, os, shutil, time, zipfile
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import run_study as r

ROOT=Path(__file__).resolve().parent
CUTS=('suffix','even')
LOSSES=('kd','gated_kd')
SEEDS=(42,73,101)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def key(name,obj,seed):
    return f'{name}_full_{obj}_s{seed}'

def jobs(seeds):
    return [(n,o,s) for s in seeds for o in LOSSES for n in CUTS]

def check_controls(d,args,src,fit,val,ref):
    require(ref and len(ref)==len(val),'Missing or incomplete reference')
    require({x['id']:x['label'] for x in ref}=={x['id']:x['label'] for x in val},'Selector mismatch')
    sig=dict(source=r.model_digest(src),fit=r.rows_digest(fit),selector=r.rows_digest(val),length=args.max_length)
    require(read(d/'INPUTS.json')==sig,'Inputs differ from Controls')
    masks=dict(r.candidate_masks(),full12=list(range(12)))
    shared=None
    times=[]
    for s in SEEDS:
        for n in ('full12',*CUTS):
            path=d/key(n,'ce',s)
            require((path/'complete.json').is_file(),'Finish Controls first. Missing '+path.name)
            c=read(path/'contract.json')
            done=read(path/'complete.json')
            require(done['step']==args.budgets[-1] and c['seed']==s and c['keep']==masks[n] and
                c['objective']=='ce' and c['scope']=='full' and c['teacher_sha'] is None,'Wrong CE run '+path.name)
            common={k:v for k,v in c.items() if k not in ('seed','keep')}
            if shared is None:
                shared=common
                for k in ('batch','accum','max_length','lr','budgets','device','temperature','strength','save_final','keep_milestone_state'):
                    require(c[k]==getattr(args,k),'Control setting differs: '+k)
                require(c['fit']==sig['fit'] and c['selector']==sig['selector'] and c['initializer']==sig['source']
                    and c['reference_sha']==sha(json.dumps(ref,sort_keys=True).encode()),'Control input mismatch')
                for p in [ROOT/'run_study.py',ROOT/'study_core.py',ROOT/'baseline'/'experiment.py',ROOT/'baseline'/'research_core.py']:
                    require(r.file_digest(p)==c['code'][p.name],'Restore original v2 code: '+p.name)
            require(common==shared,'Mixed CE contracts')
            if n in CUTS:times.append(done['training_seconds'])
            for t in [0,*args.budgets]:
                pred=r.complete_predictions(path/f'step_{t}')
                require(pred,'Missing CE predictions '+path.name)
                r.prediction_report(ref,pred)
    print('Controls OK: 9/9. Median 8-layer training minutes:',round(float(np.median(times))/60,2),flush=True)
    return shared

def targets(d,args,src,fit,shared):
    cache=d/'teacher_fit.npz'
    meta=d/'teacher_cache.json'
    model,tok,order,_=r.load_model(src,0,'suffix',args.device)
    lengths=[]
    for i in range(0,len(fit),256):
        lengths.extend(r.tokenize(tok,fit[i:i+256],args.max_length,'cpu')['attention_mask'].sum(-1).tolist())
    groups=[(x['label'],int(l>64)) for x,l in zip(fit,lengths)]
    counts={g:groups.count(g) for g in set(groups)}
    weights=np.array([len(fit)/(len(counts)*counts[g]) for g in groups],dtype=np.float32)
    require(shared['weights_sha']==sha(weights.tobytes()),'Fit group mismatch')
    if not (meta.exists() and cache.exists()):
        print('Teacher inference on fit only. Training starts after this pass.',flush=True)
        z,_,sec=r.predict(model,tok,order,fit,args,args.device)
        require(np.isfinite(z).all(),'Nonfinite teacher logits')
        tmp=cache.with_suffix('.partial.npz')
        np.savez_compressed(tmp,logits=z)
        tmp.replace(cache)
        r.atomic_json(meta,dict(seconds=sec,rows_sha=r.rows_digest(fit),cache_sha=r.file_digest(cache)))
    del model
    gc.collect()
    if args.device=='cuda':r.torch.cuda.empty_cache()
    m=read(meta)
    require(m['rows_sha']==shared['fit'] and m['cache_sha']==r.file_digest(cache),'Teacher cache mismatch')
    with np.load(cache,allow_pickle=False) as f:z=f['logits']
    require(z.shape==(len(fit),3) and np.isfinite(z).all(),'Invalid teacher logits')
    gate=z.argmax(1)==np.array([x['label'] for x in fit])
    summary=dict(teacher='frozen pre-cut full12',fit=len(fit),teacher_sha=sha(z.tobytes()),
        active_fraction=float(gate.mean()),by_group={str(g):float(gate[[v==g for v in groups]].mean()) for g in counts})
    r.atomic_json(d/'KD_GATE.json',summary)
    print('Teacher correct on fit: %.2f%%. Only these examples receive gated KL.'%(100*gate.mean()),flush=True)
    return weights,z

def export(d,args,ref,shared):
    records={}
    files=[]
    for p in d.iterdir():
        if p.name in ('INPUTS.json','SOURCE_PROVENANCE.json','KD_GATE.json','teacher_cache.json') or p.match('STAGE_*.json'):
            files.append(p)
    files.extend([d/'reference'/k for k in ('predictions.jsonl','metrics.json')])
    gate=read(d/'KD_GATE.json') if (d/'KD_GATE.json').exists() else None
    t=args.budgets[-1]
    plan=[(n,'ce',s) for s in SEEDS for n in ('full12',*CUTS)]+jobs(SEEDS)
    for n,o,s in plan:
        name=key(n,o,s)
        path=d/name
        if not (path/'complete.json').exists():continue
        c=read(path/'contract.json')
        require(read(path/'complete.json')['step']==t and c['objective']==o and c['seed']==s,'Invalid '+name)
        if o!='ce':
            ce=read(d/key(n,'ce',s)/'contract.json')
            require(gate and c==dict(ce,objective=o,teacher_sha=gate['teacher_sha']),'Unmatched KD run '+name)
        pred=r.complete_predictions(path/f'step_{t}')
        require(pred,'Missing predictions '+name)
        row=r.prediction_report(ref,pred)
        row['btc']=1-row['lost_original_correct_rate'] if row['original_correct'] else None
        if o!='ce':
            baseline=records[key(n,'ce',s)]
            row['delta_vs_ce_pp']=100*(row['accuracy']-baseline['accuracy'])
            row['fewer_lost_vs_ce']=baseline['lost_original_correct']-row['lost_original_correct']
            row['extra_fixed_vs_ce']=row['fixed_original_wrong']-baseline['fixed_original_wrong']
        records[name]=row
        files.extend(p for p in path.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl') and '.partial' not in p.name)
    seeds=[s for s in SEEDS if all(key(*job) in records for job in jobs([s]))]
    summary=dict(scope='Exploratory selector_val only. Reference is original full12. BTC conditioned on reference correct.',
        step=t,complete_paired_seeds=seeds,teacher_gate=gate,records=records,paired_means={},
        missing=[key(*job) for job in jobs(SEEDS) if key(*job) not in records])
    if seeds:
        for n in CUTS:
            for o in ('ce',*LOSSES):
                rows=[records[key(n,o,s)] for s in seeds]
                avg={k:float(np.mean([v[k] for v in rows])) for k in ('accuracy','lost_original_correct','fixed_original_wrong','btc','delta_vs_ce_pp','fewer_lost_vs_ce','extra_fixed_vs_ce') if rows[0].get(k) is not None}
                summary['paired_means'][n+'_'+o]=avg
                print(n,o,'accuracy %.2f%%'%(100*avg['accuracy']),'mean lost %.1f fixed %.1f'%(avg['lost_original_correct'],avg['fixed_original_wrong']))
    target=d.parent.parent/f'GR2_KD_SEND_{len(seeds)}seeds_{time.time_ns()}.zip'
    tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('KD_SUMMARY.json',json.dumps(summary,indent=2))
        for p in files:
            require(p.resolve().is_relative_to(d.resolve()),'Path outside study')
            z.write(p,p.relative_to(d))
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'ZIP CRC error')
    tmp.replace(target)
    print('Paired seeds:',seeds,'Send:',target,flush=True)
    return target

def run(args,d,mode):
    start=time.perf_counter()
    src=args.project/'studies'/args.source_study
    require(src.resolve().is_relative_to(args.project.resolve()),'Source outside project')
    model=src/'warmup_full'/'model'
    fit=r.load_rows(src/'data','fit')
    val=r.load_rows(src/'data','selector_val')
    r.validate_splits(fit,val)
    ref=r.complete_predictions(d/'reference')
    shared=check_controls(d,args,model,fit,val,ref)
    if mode=='export':return export(d,args,ref,shared)
    if mode=='check':return
    if args.device=='cuda':require(r.torch.cuda.is_available(),'CUDA unavailable')
    weights,z=targets(d,args,model,fit,shared)
    seeds=SEEDS[:1] if mode=='pilot' else SEEDS
    plan=jobs(seeds)
    masks=r.candidate_masks()
    for i,(n,o,s) in enumerate(plan,1):
        path=d/key(n,o,s)
        print(f'[{i}/{len(plan)}] {path.name}  free disk {shutil.disk_usage(d).free/2**30:.1f} GiB',flush=True)
        if args.device=='cuda' and not (path/'complete.json').exists():
            require(shutil.disk_usage(d).free>3*2**30,'Less than 3 GiB free. Free space then repeat the command.')
        r.train_run(args,model,fit,val,ref,weights,z,masks[n],'full',o,s,path)
        if i%4==0:
            r.atomic_json(d/f'STAGE_KD_{time.time_ns()}.json',dict(mode=mode,through_seed=s,
                elapsed_this_invocation=time.perf_counter()-start,addon_sha=r.file_digest(Path(__file__))))
            result=export(d,args,ref,shared)
    print('KD stage complete.',flush=True)
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['check','pilot','all','export'])
    mode=cli.parse_args().mode
    args=r.parse_args(['--project',str(ROOT.parent),'--stage','losses'])
    r.torch.set_num_threads(4)
    d=ROOT/'runs'/args.study
    require((d/'INPUTS.json').exists(),'Put GR2_KD.py beside run_study.py and finish Controls first.')
    with r.study_lock(d):run(args,d,mode)
