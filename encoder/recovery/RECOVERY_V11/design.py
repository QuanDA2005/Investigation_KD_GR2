"""V11 fixed MNLI train slice and static, fit-only intervention groups."""
import hashlib, json, random
from collections import defaultdict,Counter
from pathlib import Path
SEEDS=(12042,14042,16042)
ARMS=('ce_more','kd_more','fit12','fit8','repair','guard_only','permuted_guard','swap_guard','full_guard','repair_guard')
STEPS=1000
def require(x,msg):
    if not x:raise ValueError(msg)
def sha(x):return hashlib.sha256(x).hexdigest()
def key(x):return sha(' '.join(x.lower().split()).encode())
def digest(rows):
    return sha(''.join(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n' for x in rows).encode())
def fresh(path):
    import pyarrow.parquet as pq
    require(sha(path.read_bytes())=='1c1de03640b168e410aabfca19e7cc2f3dfcd7f0e126e935674e56fb102c4529','MNLI train hash')
    t=pq.ParquetFile(path);cand={}
    require(json.loads(t.schema_arrow.metadata[b'huggingface'])['info']['features']['label']['names']==['entailment','neutral','contradiction'],'labels')
    for b in t.iter_batches(8192,columns=['premise','hypothesis','label','genre']):
        for x in b.to_pylist():
            if x['label']<0 or int(key(x['premise'])[:8],16)%10!=8:continue
            i=sha((x['premise']+'\0'+x['hypothesis']).encode())
            cand.setdefault(i,dict(x,id=i,label=[1,2,0][x['label']],split='selector_val'))
    old=[cand[i] for i in sorted(cand,key=lambda k:sha(('sampling42'+k).encode()))[:2000]]
    require(digest(old)=='605f4dd9d8fdd001bb881428e29a0a0a0a316107f403f64b687e50f96a5ce4e3','V8 selector')
    seen={key(x['premise']) for x in old}
    def take(prefix,split):
        out=[]
        for i in sorted(cand,key=lambda k:sha((prefix+k).encode())):
            x=cand[i];k=key(x['premise'])
            if k in seen:continue
            seen.add(k);out.append(dict(x,split=split))
            if len(out)==3000:return out
        raise ValueError('insufficient separate premises')
    former=take('V10B-check-','v10b_internal')
    require(digest(former)=='6873d94229aee4e9dfc51e633efeac6ae3db9b82852320a8feec049104be27df','V10B exclusions')
    return take('V11-fixed-recovery-','v11_internal')
def masks(y,f,e,a,seed):
    """R = 6 wrong, F and 8 correct. Shuffle only among mistakes in same ordered confusion cell."""
    n=len(y)
    require(n and len(f)==len(e)==len(a)==n,'row count')
    bins=defaultdict(list);R=[];K=[]
    for i,(lab,full,eight,six) in enumerate(zip(y,f,e,a)):
        require(all(int(c) in (0,1,2) for c in (lab,full,eight,six)),'class')
        K.append(int(six==lab))
        R.append(int(six!=lab and full==lab and eight==lab))
        if six!=lab:bins[(int(lab),int(six))].append(i)
    rng=random.Random(710000+seed);P=[0]*n;counts={}
    for cell,ids in sorted(bins.items()):
        count=sum(R[i] for i in ids)
        for i in rng.sample(ids,count):P[i]=1
        counts[str(cell)]=[count,len(ids)]
    require(sum(R)==sum(P) and not any(k*(r+p) for k,r,p in zip(K,R,P)),'invalid assignment')
    return R,K,P,dict(n=n,rescue=sum(R),protect=sum(K),permuted_overlap=sum(i*j for i,j in zip(R,P)),by_gold_and_old_prediction=counts)
def target_swap(y,a,R,s):
    groups=defaultdict(list);order=list(range(len(y)));rng=random.Random(881100+s)
    for i,flag in enumerate(R):
        if flag:groups[(int(y[i]),int(a[i]))].append(i)
    for g in groups.values():
        rng.shuffle(g)
        for i,j in zip(g,g[1:]+g[:1]):order[i]=j
    require(sorted(order)==list(range(len(y))),'not a permutation')
    return order
def contrast_rows():
    return [('repair_guard','kd_more'),('kd_more','start6'),('ce_more','start_ce'),('fit12','kd_more'),('fit8','fit12'),('repair','fit8'),('repair_guard','repair'),('repair_guard','guard_only'),('repair_guard','permuted_guard'),('repair_guard','swap_guard'),('repair_guard','full_guard'),('repair_guard','start8')]
