"""Retrospective, no training. Rank within the cases F got right. Use only step 100 to score."""
from pathlib import Path
import sys, statistics as st, zipfile, csv, io, hashlib, collections
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'REP_V3'))
from audit_logits import read,ok,margin
archive=here.parent/'evidence/KD_1798316466264687000/GR2_KD_SEND_3seeds_1798316466264687000.zip'
seeds=(42,73,101)
def save(file,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    p=here/file
    if p.exists():
        if p.read_bytes()!=s.getvalue().encode():raise ValueError('Existing results differ')
    else:
        with p.open('xb') as f:f.write(s.getvalue().encode())
def get(a,t,s):
    v=read(z,f'{a}_s{s}/step_{t}')
    if any((x['id'],x['label'],x['premise_group'])!=(y['id'],y['label'],y['premise_group']) for x,y in zip(v,F)) or len(v)!=len(F):raise ValueError('bad alignment')
    return v
def rank(v):
    return {i:j for j,i in enumerate(sorted(idx,key=lambda i:(margin(v[i]),F[i]['id'])))}
def evaluate(subset,B,T):
    harmed=sum(ok(B[i]) and not ok(T[i]) for i in subset)
    spared=sum(not ok(B[i]) and ok(T[i]) for i in subset)
    return dict(size=len(subset),student_miss=sum(not ok(T[i]) for i in subset),harm=harmed,spared=spared,net= harmed-spared)
rows=[];states=[]
with zipfile.ZipFile(archive) as z:
    F=read(z,'reference')
    idx=[i for i,x in enumerate(F) if ok(x)]
    if len(idx)!=1630:raise ValueError('Unexpected selector')
    rf=rank(F)
    for obj in ('ce','kd','gated_kd'):
        for s in seeds:
            a='suffix_full_'+obj
            b='full12_full_ce'
            S=get(a,100,s);C=get(b,100,s)
            rs=rank(S);rc=rank(C)
            score={'F_weak':lambda i:-rf[i],'student_weak':lambda i:-rs[i],
                   'F_minus_S':lambda i:rf[i]-rs[i],'C_minus_S':lambda i:rc[i]-rs[i],
                   'C_correct_then_S_weak':lambda i:(ok(C[i]),-rs[i])}
            order={key:sorted(idx,key=lambda i:(f(i),F[i]['id']),reverse=True) for key,f in score.items()}
            for r in seeds:
                B=get(b,1000,r);T=get(a,1000,r)
                info=dict(obj=obj,scorer=s,outcome=r,pair='same' if s==r else 'other')
                for u in [1,0]:
                    for v in [1,0]:
                        selected=[i for i in idx if ok(C[i])==u and ok(S[i])==v]
                        states.append(dict(**info,C100=u,S100=v,**evaluate(selected,B,T)))
                for k in [50,100,200]:
                    for key in order:
                        rows.append(dict(**info,k=k,rule=key,**evaluate(order[key][:k],B,T)))
save('screen.csv',rows);save('states.csv',states)
def aggregate(rows,keys):
    d=collections.defaultdict(list)
    for row in rows:d[tuple(row[k] for k in keys)].append(row)
    for k,v in d.items():
        yield dict(zip(keys,k),**{m:st.mean(x[m] for x in v) for m in ('size','student_miss','harm','spared','net')})
agg=list(aggregate(rows,['obj','pair','k','rule']))
state=list(aggregate(states,['obj','pair','C100','S100']))
save('screen_mean.csv',agg);save('states_mean.csv',state)
for x in agg+state:
    if x.get('k',100)==100 and x['pair']=='other':
        print(' '.join(str(round(v,2)) if isinstance(v,float) else str(v) for v in x.values()))
