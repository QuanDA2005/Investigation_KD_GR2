"""Place beside run_study.py. Read completed Controls runs only. Never load weights."""
from pathlib import Path
import json, zipfile, hashlib, time, sys
import numpy as np

ROOT=Path(__file__).resolve().parent
PANELS={'recovery_v2':[42,73,101], 'confirm_v2':[10001,20001,30001]}
MASKS={'full12':list(range(12)), 'suffix':list(range(8)), 'even':[0,2,3,5,6,8,9,11]}
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def predictions(folder,ref=None):
    data=(folder/'predictions.jsonl').read_bytes()
    m=read(folder/'metrics.json')
    if hashlib.sha256(data).hexdigest()!=m['predictions_sha256'] or m['split']!='selector_val':
        raise ValueError(f'Bad prediction digest or split in {folder}')
    rows=[json.loads(l) for l in data.splitlines() if l.strip()]
    byid={r['id']:r for r in rows}
    if len(byid)!=len(rows) or len(rows)!=m['n'] or not rows: raise ValueError('Bad IDs/count')
    if ref is not None:
        if set(byid)!={r['id'] for r in ref}: raise ValueError('ID mismatch')
        rows=[byid[r['id']] for r in ref]
        for a,b in zip(rows,ref):
            if any(a[k]!=b[k] for k in ('label','premise_group','tokens','genre')): raise ValueError('Metadata mismatch')
    if any(r['label'] not in range(3) or r['prediction'] not in range(3) for r in rows): raise ValueError('Bad class')
    ok=np.array([float(r['label']==r['prediction']) for r in rows])
    if abs(ok.mean()-m['accuracy'])>1e-7:raise ValueError('Accuracy mismatch')
    return rows,ok

def comparison(a,b,groups):
    # Average paired correctness differences over the fixed seeds first.
    diff=(a-b).mean(axis=0)
    sums=np.bincount(groups,weights=diff)
    counts=np.bincount(groups)
    rng=np.random.default_rng(3601)
    draws=[]
    for _ in range(50):
        i=rng.integers(0,len(counts),size=(100,len(counts)))
        draws.extend(100*sums[i].sum(axis=1)/counts[i].sum(axis=1))
    return dict(delta_pp=float(100*diff.mean()),per_seed_pp=(100*(a-b).mean(axis=1)).tolist(),
        premise_bootstrap95_pp=np.percentile(draws,[2.5,97.5]).tolist(),
        mean_fixed=float(((a>b).sum(axis=1)).mean()),mean_lost=float(((a<b).sum(axis=1)).mean()))

def panel(folder,seeds):
    ref,_=predictions(folder/'reference')
    groups=np.unique([r['premise_group'] for r in ref],return_inverse=True)[1]
    hashref=hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest()
    data={}; missing=[]; base=None
    for name,keep in MASKS.items():
        for seed in seeds:
            run=folder/f'{name}_full_ce_s{seed}'
            if not (run/'complete.json').exists():
                missing.append(run.name);continue
            c=read(run/'contract.json')
            if c['keep']!=keep or c['seed']!=seed or c['scope']!='full' or c['objective']!='ce' or c['reference_sha']!=hashref or c['budgets']!=[100,1000] or read(run/'complete.json')['step']!=1000:
                raise ValueError('Unexpected control contract '+run.name)
            common={k:v for k,v in c.items() if k not in ('keep','seed')}
            if base is None:base=common
            if base!=common:raise ValueError('Mixed protocols')
            for step in (0,100,1000):
                data[name,seed,step]=predictions(run/f'step_{step}',ref)[1]
    out=dict(seeds=seeds,n=len(ref),premises=len(set(groups)),missing=missing,
        complete_runs=9-len(missing),accuracy_pct={f'{n}_{s}_{t}':float(100*x.mean()) for (n,s,t),x in data.items()})
    if not missing:
        x={name:np.stack([data[name,s,1000] for s in seeds]) for name in MASKS}
        out['mean_pct']={n:float(100*v.mean()) for n,v in x.items()}
        out['step1000']={a+'_minus_'+b:comparison(x[a],x[b],groups) for a,b in
            [('suffix','full12'),('suffix','even'),('even','full12')]}
    return out

def export(root):
    report={'scope':'MNLI selector_val. Intervals resample premises 5000 times conditional on fixed runs. Exploratory only.'}
    files=[]
    for name,seeds in PANELS.items():
        d=root/'runs'/name
        if not (d/'reference'/'metrics.json').exists():continue
        result=panel(d,seeds)
        report[name]=result
        print(name,result['complete_runs'],'/ 9 completed',result.get('mean_pct','partial'))
        for k,v in result.get('step1000',{}).items(): print(k,round(v['delta_pp'],3),'pp',v['premise_bootstrap95_pp'])
        for p in d.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl') and '.partial' not in p.name and p.resolve().is_relative_to(d.resolve()):
                files.append(p)
    if not files:raise SystemExit('No reference yet. Wait for the first evaluation.')
    target=root/f'GR2_SEND_{time.time_ns()}.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('CONTROL_SUMMARY.json',json.dumps(report,indent=2))
        for p in files:z.write(p,p.relative_to(root))
    with zipfile.ZipFile(target) as z:
        if z.testzip():raise ValueError('ZIP CRC failed')
    print('Send this ZIP:',target)

if __name__=='__main__':export(ROOT)
