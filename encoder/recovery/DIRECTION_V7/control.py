"""Descriptive same-depth counterfactual. All six ordered seed pairs, conditional on one warmup."""
from audit_errors import *
import itertools,random
def avg(q):return st.fmean(q)
def summarize(pair):
    n=len(F)
    d={}
    for k,g in pair.items():
        d[k]=dict(mean=sum(g),nfr_pct=100*sum(g)/n)
    return d
def interval(d):
    by=collections.defaultdict(list)
    for r,x in zip(F,d):by[r['premise_group']].append(x)
    groups=[(sum(x),len(x)) for x in by.values()]
    rng=random.Random(261229)
    dist=[]
    for j in range(2000):
        a,b=zip(*rng.choices(groups,k=len(groups)))
        dist.append(100*sum(a)/sum(b))
    dist.sort()
    return [dist[49],dist[1949]]
with zipfile.ZipFile(path) as z:
    def bits(x):return [[int(ok(y)) for y in a] for a in x]
    f=bits(full)
    def reg(a,b):
        return [avg(a[j][i]*(1-b[k][i]) for j,k in itertools.permutations(range(3),2)) for i in range(len(F))]
    def change(x,y):return [a-b for a,b in zip(x,y)]
    out={}
    for m in ('suffix','even'):
        for o in ('ce','kd','gated_kd'):
            g=bits(load(m,o,z))
            A,B,C,D=reg(f,f),reg(f,g),reg(g,f),reg(g,g)
            row=summarize(dict(full_full=A,full_small=B,small_full=C,small_small=D))
            gap=change(B,A)
            row['excess_pp']=100*avg(gap)
            row['ci95_conditional']=interval(gap)
            assert abs(sum(B)-sum(C)-(sum(map(sum,f))-sum(map(sum,g)))/3)<1e-6
            out[m+'_'+o]=row
            print(m,o,[round(sum(x),2) for x in [A,B,C,D]],round(row['excess_pp'],3),row['ci95_conditional'])
    p=here/'control.json'
    if not p.exists():p.write_text(json.dumps(out,indent=2))
    else:assert json.loads(p.read_text())==out

