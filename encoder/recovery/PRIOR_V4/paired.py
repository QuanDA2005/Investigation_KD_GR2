"""Paired, descriptive validation audit. Standard library only. No fitting or test data."""
from pathlib import Path
import csv,zipfile,sys,json,hashlib,statistics,random,collections
root=Path(__file__).resolve().parent
p=Path(sys.argv[1]) if len(sys.argv)>1 else next((root.parent/'evidence/KD_1798316466264687000').glob('*3seeds*.zip'))
z=zipfile.ZipFile(p)
seeds=[42,73,101]
def load(name):
 data=z.read(name+'/predictions.jsonl')
 assert hashlib.sha256(data).hexdigest()==json.loads(z.read(name+'/metrics.json'))['predictions_sha256']
 rows=[json.loads(v) for v in data.splitlines()]
 assert len(rows)==len(set(x['id'] for x in rows))==2000
 assert all(x['prediction']==max(range(3),key=x['logits'].__getitem__) for x in rows)
 return rows
ref=load('reference')
groups=[v['premise_group'] for v in ref]
F=[v['prediction']==v['label'] for v in ref]
def predictions(n,o,s,t=1000):
 rows=load(f'{n}_full_{o}_s{s}/step_{t}')
 assert all(all(a[k]==b[k] for k in ('id','premise_group','label','genre','tokens')) for a,b in zip(ref,rows))
 return [x['prediction']==x['label'] for x in rows]
def write(name,rows):
 with (root/name).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(delta):
 by=collections.defaultdict(list)
 for g,d in zip(groups,delta):by[g].append(d)
 pairs=[(sum(arr),len(arr)) for arr in by.values()]
 rng=random.Random(119)
 samples=[]
 for _ in range(5000):
  rep=rng.choices(pairs,k=len(pairs))
  x,n=map(sum,zip(*rep));samples.append(100*x/n)
 samples.sort()
 return [round(samples[i],3) for i in (125,4874)]
print('F',sum(F),'groups',len(set(groups)))
rows=[];stable=[];pref=[]
for mask in ['suffix','even']:
 losses=[];early=[]
 per={k:[] for k in ['kd','gated_kd']}
 for s in seeds:
  C=predictions('full12','ce',s)
  B=predictions(mask,'ce',s)
  E=predictions(mask,'ce',s,100)
  eligible=[f and c for f,c in zip(F,C)]
  losses.append([e and not b for e,b in zip(eligible,B)])
  early.append([f and not e for f,e in zip(F,E)])
  for k in per:
   K=predictions(mask,k,s)
   d=[int(y)-int(x) for x,y in zip(B,K)]
   per[k].append(d)
   sub=[u for u,m in zip(d,eligible) if m]
   rows.append(dict(mask=mask,seed=s,method=k,eligible=sum(eligible),ce_wrong=sum(losses[-1]),rescued=sub.count(1),new_losses=sub.count(-1),net_ref=sum(sub),wins=d.count(1),harms=d.count(-1),net=sum(d),accuracy_delta_pp=sum(d)/20))
 for k,ds in per.items():
  vals=list(zip(*ds))
  delta=[sum(t)/3 for t in vals]
  intervals=ci(delta)
  rec=dict(mask=mask,method=k,any_win=sum(1 in t for t in vals),win_at_least2=sum(t.count(1)>=2 for t in vals),win_all3=vals.count((1,1,1)),any_harm=sum(-1 in t for t in vals),harm_at_least2=sum(t.count(-1)>=2 for t in vals),harm_all3=vals.count((-1,-1,-1)),both_directions=sum(1 in t and -1 in t for t in vals),mean_gain_pp=round(sum(delta)/20,3),low=intervals[0],high=intervals[1])
  print(rec);stable.append(rec)
 print('stable losses',mask,collections.Counter(map(sum,zip(*losses))))
 for ss in (0,1,2):
  for k,ds in per.items():
   for group,flag in [('early_error',True),('early_ok',False)]:
    ix=[i for i,x in enumerate(early[ss]) if F[i] and x==flag]
    subset=[ds[ss][i] for i in ix]
    pref.append(dict(mask=mask,seed=seeds[ss],method=k,group=group,n=len(ix),wins=subset.count(1),harms=subset.count(-1),delta_pp=round(100*sum(subset)/len(ix),3)))
write('paired.csv',rows);write('stability.csv',stable);write('early_groups.csv',pref)
for m in ('suffix','even'):
 for k in per:
  print(m,k,[(g,sum(r['n'] for r in pref if r['mask']==m and r['method']==k and r['group']==g),sum(r['wins']-r['harms'] for r in pref if r['mask']==m and r['method']==k and r['group']==g)) for g in ('early_error','early_ok')])

