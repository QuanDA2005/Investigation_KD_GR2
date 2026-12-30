"""Match only V8 selector IDs in local train parquet. Never read official splits."""
from pathlib import Path
import hashlib, json, zipfile, re, csv, collections, math, statistics
H=Path(__file__).resolve().parent
D=H.parent/'COMPAT_V8'/'RESULTS_1798561958532516900'
Z=D/'COMPAT_SEND_3seeds_1798561958532516900.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(Z.read_bytes())=='4bfc69d3cddb2d52dd7099abd9db5ffc0b68eb224fe5028f1bf09348bb60ba3e'
z=zipfile.ZipFile(Z)
def get(a,s,k=1000):
 p=f'{a}_s{s}/step_{k}/'
 b=z.read(p+'predictions.jsonl')
 met=json.loads(z.read(p+'metrics.json'))
 assert met['split']=='selector_val' and sha(b)==met['predictions_sha256']
 return list(map(json.loads,b.splitlines()))
seeds=[12042,14042,16042]
F=get('12_ce',seeds[0],0)
N=len(F);I=range(N)
yy=[x['label'] for x in F]
def table(name,rows):
 path=H/(name+'.csv')
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def source():
 import pyarrow.parquet as pq
 fn=H.parents[1]/'encoder/data/mnli_train_0.parquet'
 need=set(x['id'] for x in F); found={}
 for batch in pq.ParquetFile(fn).iter_batches(8192,columns=['premise','hypothesis','label','genre']):
  for row in batch.to_pylist():
   i=sha((row['premise']+'\0'+row['hypothesis']).encode())
   if i in need and i not in found:
    row.update(id=i,split='selector_val',label=[1,2,0][row['label']]);found[i]=row
 assert len(found)==N==2000,len(found)
 xs=[found[x['id']] for x in F]
 digest=sha(''.join(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n' for x in xs).encode())
 print('Reconstructed selector',len(xs),digest)
 assert digest==json.loads(z.read('plan.json'))['source']['selector']
 return xs
def features(xs):
 def tok(x):return re.findall(r"[a-z]+|[0-9]+",x.lower().replace("n't"," not"))
 neg=set('no not never neither nobody nothing nowhere none nor without'.split())
 for row in xs:
  a,b=map(lambda k:tok(row[k]),['premise','hypothesis'])
  p,h=set(a),set(b)
  yield dict(id=row['id'],hyp_words=len(b),prem_words=len(a),neg_h=int(bool(h&neg)),neg_p=int(bool(p&neg)),neg_xor=int(bool(h&neg)!=bool(p&neg)),overlap=len(p&h)/max(1,len(h)),num=int(any(w.isdigit() for w in h|p)))
if __name__=='__main__':table('text_features',list(features(source())))
