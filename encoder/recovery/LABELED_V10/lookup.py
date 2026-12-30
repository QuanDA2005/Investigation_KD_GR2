"""Source train only. Match the exact V9 crossings against existing annotations."""
from design import HERE,make
import csv,hashlib,json,zipfile,collections
import pyarrow.parquet as pq
v=HERE.parent
p=HERE.parents[1]/'encoder/data/mnli_train_0.parquet'
pairs=list(csv.DictReader((v/'MECHANISM_V9/RESULTS_1798631487599169600/pair_means.csv').open(encoding='utf-8-sig')))
f=v/'COMPAT_V8/RESULTS_1798561958532516900/COMPAT_SEND_3seeds_1798561958532516900.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(f.read_bytes())=='4bfc69d3cddb2d52dd7099abd9db5ffc0b68eb224fe5028f1bf09348bb60ba3e'
z=zipfile.ZipFile(f)
sel=list(map(json.loads,z.read('12_ce_s12042/step_0/predictions.jsonl').splitlines()))
norm=lambda s:' '.join(s.lower().split())
pre={norm(a['premise']) for a in make()}
need={a['id'] for a in sel}
allids=set();found={};n=0;over=0
def key(x,y):return sha((x+chr(0)+y).encode())
for b in pq.ParquetFile(p).iter_batches(8192,columns=['premise','hypothesis']):
    for x,y in zip(b.column(0).to_pylist(),b.column(1).to_pylist()):
        k=key(x,y);allids.add(k);n+=1
        over+=int(norm(x) in pre)
        if k in need:found[k]=(x,y)
assert len(found)==2000 and len(pairs)==993
xs=[found[a['id']] for a in sel];counts=[]
for a in pairs:
    i,j=int(a['i']),int(a['j'])
    counts.append(sum(key(xs[t][0],xs[u][1]) in allids for t,u in ((i,j),(j,i))))
summary=dict(train_rows=n,v10_unique_premises=len(pre),v10_overlap_rows=over,v9_pairs=len(counts),v9_cross_matches=sum(counts),v9_complete=counts.count(2))
print(summary);(HERE/'lookup.json').write_text(json.dumps(summary,indent=2))
