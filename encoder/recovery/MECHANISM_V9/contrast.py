"""Exploratory selector diagnostics. No training. Grouped, paired bootstrap over premises."""
from diagnostic import *
import random,math
rng=random.Random(9301)
def marker(i,key):
 h,p=map(int,(X[i]['neg_h'],X[i]['neg_p']))
 return [h,int(h or p),int(h!=p),p][key]
def delta(i,a='8_kd',b='6_kd'):return (hit(a,i)-hit(b,i))/3
def point(i):return 100*delta(i)
def bootdiff(ids,key,metric,adj):
 # Common-support standardized contrasts. Fixed pooled weights. Drop sparse strata.
 strata=collections.defaultdict(lambda:[[],[]])
 for i in ids:
  b=min(7,max(-3,math.floor(margin(F[i])))) if adj else 0
  strata[b][marker(i,key)].append(i)
 st=[v for v in strata.values() if min(map(len,v))>=5]
 included=sum((g[0]+g[1] for g in st),[])
 if not included:return []
 weights=[(len(l)+len(r))/len(included) for l,r in st]
 val=[metric(i) for i in I]
 groups=list(set(F[i]['premise_group'] for i in included));groups.sort()
 codes={g:j for j,g in enumerate(groups)}
 gi={i:codes[F[i]['premise_group']] for i in included}
 def calc(w):
  def avg(ids):
   den=sum(w[gi[i]] for i in ids)
   return sum(w[gi[i]]*val[i] for i in ids)/den
  return sum(c*(avg(l)-avg(r)) for c,(l,r) in zip(weights,st))
 n=len(groups)
 vals=[]
 for _ in range(2000):
  w=[0]*n
  for j in rng.choices(range(n),k=n):w[j]+=1
  try:vals.append(calc(w))
  except ZeroDivisionError:pass
 vals.sort()
 return len(included),len(st),round(calc([1]*n),3),round(vals[int(len(vals)*.025)],3),round(vals[int(len(vals)*.975)],3),len(vals)
def auc(rows,ids):
 score=sorted((x['logits'][0]-max(x['logits'][1:]),yy[i]==0) for i in ids for x in [rows[i]])
 import itertools
 w=n=p=0
 for _,g in itertools.groupby(score,lambda x:x[0]):
  a=list(g);pos=sum(i[1] for i in a);neg=len(a)-pos
  w+=pos*(n+neg/2);p+=pos;n+=neg
 return 100*w/(p*n)
def calibration(a,s):
 rows=R[a,s]
 m=[x['logits'][0]-max(x['logits'][1:]) for x in rows]
 alt=[1+int(x['logits'][2]>x['logits'][1]) for x in rows]
 pred0=[x['prediction'] for x in rows]; pred1=pred0.copy()
 folds=[int(sha(('v9fold'+x['premise_group']).encode())[:8],16)%5 for x in F];bias=[]
 assert min(folds.count(k) for k in range(5))>250
 for k in range(5):
  train=[i for i in I if folds[i]!=k]
  cand=sorted(range(-60,61),key=abs)
  b=max(cand,key=lambda h:sum((0 if m[i]+h*.05>=0 else alt[i])==yy[i] for i in train))*.05
  bias.append(round(b,2))
  for i in I:
   if folds[i]==k:pred1[i]=0 if m[i]+b>=0 else alt[i]
 ok0=sum(x==y for x,y in zip(pred0,yy));ok1=sum(x==y for x,y in zip(pred1,yy))
 gain=sum((pred1[i]==0)-(pred0[i]==0) for i in I if yy[i]==0)
 harm=sum((pred1[i]==0)-(pred0[i]==0) for i in I if yy[i]!=0)
 return dict(arm=a,seed=s,bias=str(bias),before=ok0/20,oof=ok1/20,extra_C=gain,extra_false_C=harm)
if __name__=='__main__':
 contrasts=[]
 for y in range(3):
  ids=[i for i in I if yy[i]==y]
  for key in ([0,1,2,3] if y==0 else [0]):
   for adj in [0,1]:
    for a,b in [('8_kd','6_kd'),('8_ce','6_ce'),('12_ce','6_kd'),('6_kd','6_ce')]:
     result=bootdiff(ids,key,lambda i:100*delta(i,a,b),adj)
     if not result:continue
     row=dict(y=y,key=['H','either','xor','P'][key],adjust=adj,contrast=a+'-'+b,absent=sum(marker(i,key)==0 for i in ids),present=sum(marker(i,key) for i in ids))
     row.update(dict(zip(['included','strata','delta_pp','lo','hi','valid'],result)));contrasts.append(row)
     if key==0 and (y==0 or a=='8_kd'): print(*row.values(),flush=True)
 table('contrasts',contrasts)
 au=[];cal=[]
 for a in ['12_ce','8_ce','6_ce','8_kd','6_kd','6_gated_kd']:
  for h in [-1,0,1]:
   ids=[i for i in I if h==-1 or marker(i,0)==h];pos=[i for i in ids if yy[i]==0]
   aucs=[auc(R[a,s],ids) for s in seeds];rec=[100*sum(R[a,s][i]['prediction']==0 for i in pos)/len(pos) for s in seeds]
   row=dict(arm=a,H=h,n=len(ids),nC=len(pos),auc=round(mean(aucs),3),recall=round(mean(rec),3),perseed=str([round(x,2) for x in rec]))
   print(*row.values(),flush=True);au.append(row)
  if a in ('6_ce','6_kd','8_kd'):
   for s in seeds:cal.append(calibration(a,s));print(cal[-1])
 table('auc',au);table('offset',cal)
