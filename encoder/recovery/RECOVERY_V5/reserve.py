"""Deterministic new internal evaluation set, derived exclusively from MNLI train."""
from pathlib import Path
import hashlib,json
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def group(x):return sha(' '.join(x.lower().split()))
def reserve(path):
    import pyarrow.parquet as pq
    q=pq.ParquetFile(path)
    meta=json.loads(q.schema_arrow.metadata[b'huggingface'])
    if meta['info']['features']['label']['names']!=['entailment','neutral','contradiction']:raise ValueError('Unexpected labels')
    cand={}
    for batch in q.iter_batches(batch_size=4096,columns=['premise','hypothesis','genre','label']):
        for x in batch.to_pylist():
            g=group(x['premise'])
            if int(g[:8],16)%10!=9 or x['label']<0:continue
            i=sha(x['premise']+'\0'+x['hypothesis'])
            cand.setdefault(i,(g,dict(x,split='reserve_v5',id=i,label=[1,2,0][x['label']])))
    prior={cand[k][0] for k in sorted(cand,key=lambda k:sha('sampling42'+k))[:2000]}
    out=[]
    for k in sorted(cand,key=lambda k:sha('rep-v5-blind-'+k)):
        g,x=cand[k]
        if g in prior:continue
        prior.add(g);out.append(x)
        if len(out)==3000:return out
    raise ValueError('Not enough independent premises')
def signature(rows):
    return sha(''.join(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n' for x in rows))
if __name__=='__main__':
    path=Path(__file__).resolve().parents[2]/'encoder/data/mnli_train_0.parquet'
    print(hashlib.sha256(path.read_bytes()).hexdigest(),signature(reserve(path)))
