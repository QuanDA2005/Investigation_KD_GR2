"""Exploratory analysis of existing exports. No training. Python stdlib."""
from pathlib import Path
import statistics as st, sys, math, zipfile, json, random, hashlib
from collections import Counter,defaultdict
root=Path(__file__).resolve().parent
v2=root.parent
sys.path.insert(0,str(v2/'REP_V3'))
from audit_logits import read,ok
p=next((v2/'evidence').glob('KD_*/GR2_KD_SEND_3seeds_*.zip'))
def acc_loss(rows):
    nll=[]
    for x in rows:
        z=x['logits']
        l=z[x['label']]
        nll.append(math.log(sum(math.exp(a-l) for a in z)))
    return {'acc':100*st.mean(map(ok,rows)),'nll':st.mean(nll),'output_counts':dict(Counter(x['prediction'] for x in rows))}
def bootstrap(a,b):
    # Per-premise cluster resampling. The statistic is example-weighted.
    groups=defaultdict(list)
    for i,k in enumerate(keys):
        groups[k[2]].append(sum(int(ok(x[i]))-int(ok(y[i])) for x,y in zip(a,b))/len(a))
    stats=[(sum(h),len(h)) for h in groups.values()]
    gen=random.Random(224)
    d=[]
    for _ in range(5000):
        u,v=zip(*gen.choices(stats,k=len(stats)))
        d.append(100*sum(u)/sum(v))
    d.sort()
    return {'delta_pp':100*sum(v for v,n in stats)/len(keys),'percentile95':[d[124],d[4874]],'premises':len(groups)}
res={'archive':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'split':'selector_val only','seeds':[42,73,101]}
cache={}
with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
    base=read(z,'reference')
    ids=lambda rows:[(x['id'],x['label'],x['premise_group']) for x in rows]
    keys=ids(base)
    assert len(keys)==len(set(keys))==2000
    res['before_pruning']=acc_loss(base)
    for mask in ['suffix','even','full12']:
        for t in [0,100,1000]:
            arr=[read(z,f'{mask}_full_ce_s{s}/step_{t}') for s in res['seeds']]
            assert all(ids(x)==keys for x in arr)
            cache[mask,t]=arr
            metrics=[acc_loss(x) for x in arr]
            res[f'{mask}_{t}']={k:st.mean(x[k] for x in metrics) for k in ('acc','nll')}
            res[f'{mask}_{t}']['per_seed']=metrics
    for t in [0,100,1000]:
        res[f'suffix_minus_even_{t}']=bootstrap(cache['suffix',t],cache['even',t])
    res['suffix_minus_full12_1000']=bootstrap(cache['suffix',1000],cache['full12',1000])
    res['disagreements_1000']=[]
    for x,y in zip(cache['suffix',1000],cache['even',1000]):
        res['disagreements_1000'].append(dict(Counter(('suffix' if ok(a) else 'even') for a,b in zip(x,y) if ok(a)!=ok(b))))
for k,d in res.items():print(k,{a:val for a,val in d.items() if a!='per_seed'} if isinstance(d,dict) else d)
out=root/'audit_ce.json'
s=json.dumps(res,indent=2)
if out.exists():assert json.loads(out.read_text())==json.loads(s)
else:out.write_text(s)

