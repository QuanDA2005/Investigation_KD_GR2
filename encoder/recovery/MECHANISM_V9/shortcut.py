"""Frozen unigram Naive Bayes diagnostic. Fit split only, no deep model training."""
from diagnostic import *
def train_rows():
 import pyarrow.parquet as pq
 fn=H.parents[1]/'encoder/data/mnli_train_0.parquet'
 found={}
 for batch in pq.ParquetFile(fn).iter_batches(8192,columns=['premise','hypothesis','label','genre']):
  for row in batch.to_pylist():
   g=sha(' '.join(row['premise'].lower().split()).encode())
   if int(g[:8],16)%10>=8 or row['label']<0:continue
   i=sha((row['premise']+'\0'+row['hypothesis']).encode())
   if i not in found:
    row.update(id=i,split='fit',label=[1,2,0][row['label']]);found[i]=row
 rows=[found[i] for i in sorted(found,key=lambda x:sha(('sampling42'+x).encode()))[:40000]]
 digest=sha(''.join(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n' for x in rows).encode())
 assert digest==json.loads(z.read('plan.json'))['source']['fit']
 assert not set(x['premise_group'] for x in F).intersection(sha(' '.join(r['premise'].lower().split()).encode()) for r in rows)
 print('fit',digest)
 return rows
def tokens(t):return re.findall('[a-z]+',t.lower().replace("n't"," not"))
def score(train,sel,side,exclude=False):
 cnt=[co() for j in range(3)]
 skip=set('no not never neither nobody nothing nowhere none nor without'.split()) if exclude else set()
 def terms(x):return [w for w in tokens(x[side]) if w not in skip]
 for x in train:cnt[x['label']].update(terms(x))
 vocab=set().union(*cnt);den=[sum(c.values())+len(vocab) for c in cnt]
 def pred(x):
  ts=[t for t in terms(x) if t in vocab]
  vals=[sum(math.log((cnt[j][t]+1)/den[j]) for t in ts) for j in range(3)]
  return max(range(3),key=vals.__getitem__)
 return [pred(x) for x in sel]
if __name__=='__main__':
 sel=source();train=train_rows();out=[]
 for side,exclude in [('hypothesis',False),('hypothesis',True),('premise',False)]:
  pr=score(train,sel,side,exclude)
  print(side,exclude,'acc',sum(pr[i]==yy[i] for i in I)/20)
  for y in [-1,0,1,2]:
   for h in [-1,0]:
    for b in [0,1]:
     g=[i for i in I if (yy[i]==y or y<0) and (h<0 or not int(X[i]['neg_h'])) and int(pr[i]==yy[i])==b]
     if not g:continue
     row=dict(side=side,exclude=exclude,label=y,H=h,NBcorrect=b,n=len(g),avg8=round(mean(hit('8_kd',i) for i in g)*100/3,2),avg6=round(mean(hit('6_kd',i) for i in g)*100/3,2),gap=round(mean(loss(i) for i in g)*100,2))
     out.append(row)
     if (y==0 or y<0) and (h<0 or y==0):print(*row.values())
 table('shortcut',out)
