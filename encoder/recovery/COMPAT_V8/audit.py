"""Read-only reanalysis of frozen selector outputs. Python 3.9+, stdlib. Run with -B."""
from pathlib import Path
import sys, zipfile, collections, random, statistics, json, math, csv, hashlib, io
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'REP_V3'))
from audit_logits import read, ok, margin
archive=here.parent/'evidence/KD_1798316466264687000/GR2_KD_SEND_3seeds_1798316466264687000.zip'
seeds=(42,73,101)
arms={'Fplus':'full12_full_ce','CE':'suffix_full_ce','KD':'suffix_full_kd','Gate':'suffix_full_gated_kd',
      'EvenCE':'even_full_ce','EvenKD':'even_full_kd','EvenGate':'even_full_gated_kd'}
def save(name,rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    path=here/name
    data=stream.getvalue().encode()
    if path.exists():
        if path.read_bytes()!=data: raise ValueError(f'Different existing output {name}')
    else:
        with path.open('xb') as f: f.write(data)
def check(rows):
    if [(x['id'],x['label'],x['premise_group']) for x in rows]!=tags: raise ValueError('ID mismatch')
    if not all(len(x['logits'])==3 and all(map(math.isfinite,x['logits'])) and x['prediction']==max(range(3),key=x['logits'].__getitem__) for x in rows): raise ValueError('bad predictions')
    return [int(ok(x)) for x in rows]
with zipfile.ZipFile(archive) as z:
    if z.testzip(): raise ValueError('CRC')
    F=read(z,'reference')
    tags=[(x['id'],x['label'],x['premise_group']) for x in F]
    n=len(tags)
    if n!=2000 or len({x[0] for x in tags})!=n: raise ValueError('bad reference')
    f=check(F)
    gate=json.loads(z.read('KD_GATE.json'))
    data={(a,t):[check(read(z,f'{key}_s{s}/step_{t}')) for s in seeds] for a,key in arms.items() for t in [100,1000]}
print('Source SHA256',hashlib.sha256(archive.read_bytes()).hexdigest())
print('Teacher gate fit',gate['active_fraction'],'selector',sum(f)/n)
groups=collections.defaultdict(list)
for i,(_,_,g) in enumerate(tags):groups[g].append(i)
G=list(groups.values())
print('Premises',len(G))
def loss(x): return [a*(1-b) for a,b in zip(f,x)]
def gain(x): return [(1-a)*b for a,b in zip(f,x)]
def counts(x):
    l=sum(loss(x));g=sum(gain(x))
    if sum(x)-sum(f)!=g-l:raise ValueError('accounting')
    return [100*sum(x)/n,l,g,100*l/n,100*l/sum(f),100*g/(n-sum(f))]
names=['accuracy','lost','fixed','nfr','lost_per_old_correct','fixed_per_old_wrong']
def avgrows(rows):return [statistics.mean(v) for v in zip(*rows)]
results=[];traj=[]
for (a,t),runs in data.items():
    metrics=list(map(counts,runs))
    for seed,row in zip([*seeds,'mean'],metrics+[avgrows(metrics)]):
        results.append(dict(arm=a,step=t,seed=seed,**dict(zip(names,row))))
    print(a,t,*(round(x,3) for x in avgrows(metrics)))
    if t==1000:
        cells=[collections.Counter((old,early,late) for old,early,late in zip(f,b,c)) for b,c in zip(data[a,100],runs)]
        for old in (1,0):
            for early in (1,0):
                for late in (1,0):
                    traj.append(dict(arm=a,F=old,at100=early,at1000=late,mean_count=statistics.mean(c[old,early,late] for c in cells)))
save('scores.csv',results)
save('trajectory.csv',traj)
# Cluster bootstrap of paired item-level differences, averaging across fixed seeds FIRST.
# Resample whole premises with replacement. Same replicates for all contrasts.
contrasts=[(('Gate',1000),('Fplus',1000)),(('CE',1000),('Fplus',1000)),(('KD',1000),('Fplus',1000)),
           (('Gate',1000),('CE',1000)),(('Gate',1000),('KD',1000)),(('KD',1000),('CE',1000)),
           (('EvenGate',1000),('Fplus',1000))]+[((a,1000),(a,100)) for a in ['CE','KD','Gate','Fplus']]
paired=[]
for A,B in contrasts:
    rng=random.Random(20261229)
    d=[sum(u[i]-v[i] for u,v in zip(data[A],data[B])) for i in range(n)]
    # positive L means more regressions for A, positive P means more fixes for A
    blocks=[(len(g),-sum(d[i]*f[i] for i in g),sum(d[i]*(1-f[i]) for i in g)) for g in G]
    def stat(blocks):
        N,L,P=map(sum,zip(*blocks))
        return [100*x/(N*len(seeds)) for x in [P-L,L,P]]
    est=stat(blocks)
    boot=list(zip(*(stat(rng.choices(blocks,k=len(G))) for _ in range(4000))))
    for k,key in enumerate(['acc','nfr','positive_flip_rate']):
        series=sorted(boot[k])
        single=[100*(counts(x)[[0,1,2][k]]-counts(y)[[0,1,2][k]])/(100 if k==0 else n) for x,y in zip(data[A],data[B])]
        if abs(statistics.mean(single)-est[k])>1e-8:raise ValueError('inconsistent delta')
        paired.append(dict(A=A[0],tA=A[1],B=B[0],tB=B[1],metric=key,pp=est[k],lo=series[99],hi=series[3899],**dict(zip(['seed42','seed73','seed101'],single))))
    print(A,B,[(round(x['pp'],3),round(x['lo'],3),round(x['hi'],3)) for x in paired[-3:]])
save('paired.csv',paired)
# Descriptive bucket diagnostic. Labels used only to score the selector, not for training.
eligible=sorted([i for i,v in enumerate(f) if v],key=lambda i:(margin(F[i]),tags[i][0]))
bucket=[]
for j in range(5):
    ix=eligible[j*len(eligible)//5:(j+1)*len(eligible)//5]
    for a in arms:
        x=data[a,1000]; y=data['Fplus',1000]
        errors=lambda rs:statistics.mean(sum(1-r[i] for i in ix) for r in rs)
        excess=statistics.mean(sum(u[i]==0 and v[i]==1 for i in ix) for u,v in zip(x,y))
        avoided=statistics.mean(sum(u[i]==1 and v[i]==0 for i in ix) for u,v in zip(x,y))
        if abs(errors(x)-errors(y)-excess+avoided)>1e-8:raise ValueError('bad strata')
        bucket.append(dict(bin_low_to_high=j+1,n=len(ix),arm=a,lost=errors(x),control_lost=errors(y),only_candidate_wrong=excess,only_control_wrong=avoided,net=excess-avoided))
save('margin.csv',bucket)
