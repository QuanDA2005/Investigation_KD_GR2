"""Offline recovery ranking study. Run from the original v2 workspace."""
from pathlib import Path
import time,json,sys,zipfile,csv,shutil,argparse,statistics as st,itertools,math,gc
from reserve import reserve,signature,group
ROOT=Path(__file__).resolve().parent
V2=ROOT.parent
sys.path.insert(0,str(V2/'REP_V3'))
import run_rep as v
from run_rep import r,np,torch,need,read
OUT=ROOT/'out'
DROP=dict(suffix=[9,10,11,12],even=[2,5,8,11],swap7=[2,5,7,11],swap9=[2,5,9,11],
          late=[8,9,10,11],middle=[5,6,7,8],prefix=[1,2,3,4],spread=[3,6,9,12])
KEEP={n:[j for j in range(12) if j+1 not in rem] for n,rem in DROP.items()}
ORDER=['swap7','swap9','late','middle','prefix','spread','suffix','even']
SEEDS=(42,2042,4042)
RESERVE='c716b1d4fd561a3784d46239da136dd535dbe53d1ec82cc7cdc0c1cfb6cdefaa'
def old(n,s):return s==42 and n in ('suffix','even')
def folder(n,s):
    return v.OLD/f'{n}_full_ce_s42' if old(n,s) else OUT/'runs'/f'{n}_{s}'
def fmt(t):return f'{t/60:.1f} min'
def aligned(rows,ref):
    need(rows and len(rows)==len(ref),'Missing predictions')
    need(all(x['id']==y['id'] and x['label']==y['label'] and x['premise_group']==y['premise_group'] for x,y in zip(rows,ref)),'Prediction order or metadata')
def measures(z,y):
    need(np.isfinite(z).all(),'Nonfinite logits')
    a=z-z.max(axis=1,keepdims=True)
    idx=np.arange(len(y))
    nll=np.log(np.exp(a).sum(1))-a[idx,y]
    return float((z.argmax(1)==y).mean()),float(nll.mean())
def features(model,tok,rows,args):
    chunks=[]
    with torch.no_grad():
        for i in range(0,len(rows),args.batch):
            b=r.tokenize(tok,rows[i:i+args.batch],args.max_length,args.device)
            chunks.append(model.roberta(**b).last_hidden_state[:,0,:].float().cpu().numpy())
    return np.concatenate(chunks).astype('float64')
def ridge(x,y,test):
    mu=x.mean(0);x=x-mu
    t=np.eye(3)[y]
    gram=x.T@x
    lam=max(1e-9,0.1*np.trace(gram)/len(gram))
    return (test-mu)@np.linalg.solve(gram+lam*np.eye(len(gram)),x.T@(t-t.mean(0)))+t.mean(0)
def probe(path,fit,val,args):
    sub=sorted(fit,key=lambda x:v.digest(['probe',x['id']]))[:2048]
    for n in ORDER:
        p=OUT/'probe'/f'{n}.json'
        if p.exists():continue
        t=time.perf_counter()
        print('Frozen ridge probe',n,flush=True)
        m,tok,_,_=r.load_model(path,0,'suffix',args.device)
        r.apply_mask(m,KEEP[n],'head');m.eval()
        x=features(m,tok,sub,args);y=np.array([x['label'] for x in sub])
        z=ridge(x,y,features(m,tok,val,args))
        acc,_=measures(z,np.array([x['label'] for x in val]))
        r.atomic_json(p,dict(accuracy=acc,seconds=time.perf_counter()-t,fit=len(sub)))
        del m;gc.collect()
def stats(n,s,ref,args):
    d=folder(n,s);target=OUT/'stats'/f'{n}_{s}.json'
    if target.exists():return
    c=read(d/'contract.json');done=read(d/'complete.json')
    need(done['step']==args.budgets[-1] and c['seed']==s and c['keep']==KEEP[n] and c['scope']=='full' and c['objective']=='ce','Wrong training record')
    for k in ('batch','accum','lr','max_length','budgets'):
        need(c[k]==getattr(args,k),'Training settings differ '+k)
    logs=[json.loads(line) for line in (d/'training.jsonl').read_text().splitlines()]
    need([x['step'] for x in logs]==list(range(1,done['step']+1)) and all(math.isfinite(x['loss']) for x in logs),'Training log incomplete')
    rec=dict(mask=n,seed=s,training_s=done['training_seconds'],peak_bytes=done['peak_cuda_bytes'],reused=old(n,s))
    for t in [0]+args.budgets:
        sub=d/f'step_{t}'
        rows=v.cached(d.name+'/'+sub.name) if old(n,s) else r.complete_predictions(sub)
        aligned(rows,ref)
        acc,nll=measures(np.array([x['logits'] for x in rows]),np.array([x['label'] for x in rows]))
        rec[f'acc{t}']=acc;rec[f'nll{t}']=nll
        rec['p50_ms']=read(sub/'metrics.json')['p50_ms']
    r.atomic_json(target,rec)
def run_one(args,path,fit,val,ref,n,s):
    d=folder(n,s)
    if not old(n,s):
        if not (d/'complete.json').exists():
            required=3*1024**3 if args.device=='cuda' else 1024**2
            need(shutil.disk_usage(OUT).free>required,'Insufficient disk space. Existing checkpoints are preserved.')
        r.train_run(args,path,fit,val,ref,np.ones(len(fit),dtype='float32'),None,KEEP[n],'full','ce',s,d)
    stats(n,s,ref,args)
def policy(scores,probes):
    names=sorted(scores)
    rules={k:{n:scores[n][k]*(-1 if k.startswith('nll') else 1) for n in names} for k in ['acc0','nll0','acc100','nll100']}
    rules['ridge']={n:probes[n] for n in names}
    # Primary rule: rank by accuracy after 100 real updates. Exact ties break alphabetically.
    choices={k:sorted(names,key=lambda n:(-v[n],n))[0] for k,v in rules.items()}
    choices.update(suffix='suffix',even='even')
    return dict(rules=rules,choices=choices)
def lock_choices():
    scores={n:read(OUT/'stats'/f'{n}_42.json') for n in ORDER}
    probes={n:read(OUT/'probe'/f'{n}.json')['accuracy'] for n in ORDER}
    obj=policy(scores,probes);p=OUT/'selection.json'
    if p.exists():need(read(p)==obj,'Locked ranking differs')
    else:r.atomic_json(p,obj)
    print('Choices on selector',obj['choices'],flush=True)
def evaluate(args,path,val,ref,held,n,s):
    target=OUT/'held'/f'{n}_{s}.json'
    if target.exists():return
    need((OUT/'selection.json').is_file(),'Selection must be locked')
    d=folder(n,s)
    m,tok,order,_=r.load_model(path,0,'suffix','cpu')
    r.apply_mask(m,KEEP[n],'full')
    v.checkpoint(m,d,args.budgets[-1])
    m.to(args.device).eval()
    expected=r.complete_predictions(d/f'step_{args.budgets[-1]}')
    aligned(expected,ref)
    z,_,_=r.predict(m,tok,order,val,args,args.device)
    need(np.max(abs(z-np.array([x['logits'] for x in expected])))<.005 and z.argmax(1).tolist()==[x['prediction'] for x in expected],'Replay mismatch')
    z,_,elapsed=r.predict(m,tok,order,held,args,args.device)
    y=np.array([x['label'] for x in held]);acc,nll=measures(z,y)
    print('Reserve',n,s,acc,flush=True)
    r.atomic_json(target,dict(mask=n,seed=s,accuracy=acc,nll=nll,seconds=elapsed,correct=(z.argmax(1)==y).astype(int).tolist()))
def tau(x,y):
    diffs=[(np.sign(x[i]-x[j]),np.sign(y[i]-y[j])) for i,j in itertools.combinations(range(len(x)),2)]
    denom=math.sqrt(sum(a*a for a,b in diffs)*sum(b*b for a,b in diffs))
    return float(sum(a*b for a,b in diffs)/denom) if denom else None
def compare(sel,results):
    names=sorted(results)
    mean={n:float(np.mean(results[n])) for n in names}
    peak=max(mean.values())
    rows=[]
    for k,n in sel['choices'].items():
        score=sel['rules'].get(k)
        def corr(ns):return tau([score[x] for x in ns],[mean[x] for x in ns]) if score else None
        delta=np.mean(results[n],0)-np.mean(results['suffix'],0)
        rng=np.random.default_rng(202612)
        bs=np.array([rng.choice(delta,len(delta)).mean() for _ in range(2000)])
        rows.append(dict(rule=k,chosen=n,acc_pct=mean[n]*100,regret_pp=100*(peak-mean[n]),
            delta_suffix_pp=float(delta.mean()*100),low_pp=float(np.quantile(bs,.025)*100),high_pp=float(np.quantile(bs,.975)*100),
            tau_all=corr(names),tau_no_prefix=corr([m for m in names if m!='prefix']),tau_new=corr([m for m in names if m not in ('suffix','even')])))
    rows.append(dict(rule='uniform_expected',chosen='mean over masks',acc_pct=np.mean(list(mean.values()))*100,regret_pp=(peak-np.mean(list(mean.values())))*100))
    return rows
def table(path,rows):
    if rows:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def export():
    rows=[read(x) for x in sorted((OUT/'stats').glob('*.json'))]
    table(OUT/'selector.csv',rows)
    held=[read(x) for x in sorted((OUT/'held').glob('*.json'))]
    table(OUT/'reserve.csv',[{k:v for k,v in x.items() if k!='correct'} for x in held])
    seeds=[s for s in SEEDS[1:] if all((OUT/'held'/f'{n}_{s}.json').exists() for n in ORDER)]
    if seeds:
        res={n:[read(OUT/'held'/f'{n}_{s}.json')['correct'] for s in seeds] for n in ORDER}
        table(OUT/'comparison.csv',compare(read(OUT/'selection.json'),res))
    r.atomic_json(OUT/'progress.json',dict(selector_runs=len(rows),held_runs=len(held),complete_seeds=seeds,finished=len(seeds)==2))
    dst=ROOT/f'RECOVERY_SEND_{time.time_ns()}.zip'
    with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob('*'):
            if f.suffix not in ['.json','.csv','.jsonl'] or 'partial' in f.name:continue
            if f.parent.name.startswith('step_') and f.name!='metrics.json':continue
            z.write(f,f.relative_to(OUT))
        for f in [ROOT/'study.py',ROOT/'reserve.py']:z.write(f,f.name)
    print('SEND',dst,'complete evaluation seeds',seeds,flush=True)
def initialize(args):
    v.OUT=OUT
    path,fit,val,ref=v.prerequisites(args)
    raw=args.project/'data'/'mnli_train_0.parquet'
    need(r.file_digest(raw)=='1c1de03640b168e410aabfca19e7cc2f3dfcd7f0e126e935674e56fb102c4529','Wrong MNLI train file')
    held=reserve(raw)
    need(signature(held)==RESERVE,'Unexpected reserve digest')
    dev=r.load_rows(args.project/'studies'/args.source_study/'data','dev')
    r.validate_splits(fit+val+dev,held)
    need(len({group(x['premise']) for x in held})==len(held)==3000,'Repeated premise')
    config=dict(drop=DROP,seeds=list(SEEDS),signature=RESERVE,group_hash=[group(x['premise']) for x in held],
              hashes={f.name:r.file_digest(f) for f in [ROOT/'study.py',ROOT/'reserve.py',V2/'REP_V3'/'run_rep.py',V2/'run_study.py',V2/'study_core.py',V2/'baseline'/'experiment.py']},
              torch=str(torch.__version__),transformers=r.transformers.__version__,official_test=False,primary='acc100 vs acc0; frozen ridge and suffix controls')
    p=OUT/'protocol.json'
    if p.exists():need(read(p)==config,'Protocol changed. Preserve existing out.')
    else:r.atomic_json(p,config)
    for n in ('suffix','even'):stats(n,42,ref,args)
    print('CHECK OK. Reserve=3000. Disk free GiB',round(shutil.disk_usage(OUT).free/1024**3,1),flush=True)
    return path,fit,val,ref,held
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','screen','first','all','export'])
    cli=parser.parse_args()
    r.torch.set_num_threads(4)
    args=r.parse_args(['--project',str(V2.parent),'--stage','controls'])
    with r.study_lock(OUT):
        if cli.stage=='export':export();return
        path,fit,val,ref,held=initialize(args)
        if cli.stage=='check':return
        start=time.perf_counter()
        probe(path,fit,val,args)
        for s in SEEDS:
            for n in ORDER:
                if (OUT/'stats'/f'{n}_{s}.json').exists():continue
                print('TRAIN',n,s,'elapsed',fmt(time.perf_counter()-start),flush=True)
                run_one(args,path,fit,val,ref,n,s)
            if s==42:lock_choices()
            else:
                for n in ORDER:evaluate(args,path,val,ref,held,n,s)
            export()
            if (s==42 and cli.stage=='screen') or (s==2042 and cli.stage=='first'):break
        print('Done',fmt(time.perf_counter()-start),flush=True)
if __name__=='__main__':main()
