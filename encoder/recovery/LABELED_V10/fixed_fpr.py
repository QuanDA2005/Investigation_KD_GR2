"""Descriptive paired analysis. Thresholds here use evaluation labels, never deploy them."""
import numpy as np, csv, hashlib, zipfile, json
from design import HERE
from measure import csvtext
v=HERE.parent
f=v/'COMPAT_V8/RESULTS_1798561958532516900/COMPAT_SEND_3seeds_1798561958532516900.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(f.read_bytes())=='4bfc69d3cddb2d52dd7099abd9db5ffc0b68eb224fe5028f1bf09348bb60ba3e'
z=zipfile.ZipFile(f)
feat=list(csv.DictReader((v/'MECHANISM_V9/text_features.csv').open(encoding='utf-8-sig')))
h=np.array([int(a['neg_h']) for a in feat])
def rate(score,y,cap):
    # Highest recall at an empirical false positive rate <= cap. Ties conservative.
    order=np.sort(score[~y])[::-1]
    t=order[int(cap*len(order))]
    return 100*(score[y]>t).mean()
scores=[];ids=None
for seed in (12042,14042,16042):
    group=[]
    for a in ('8_kd','6_kd'):
        path=f'{a}_s{seed}/step_1000/'
        buf=z.read(path+'predictions.jsonl');meta=json.loads(z.read(path+'metrics.json'))
        assert sha(buf)==meta['predictions_sha256'] and meta['split']=='selector_val'
        r=list(map(json.loads,buf.splitlines()))
        assert [x['id'] for x in r]==[x['id'] for x in feat]
        ref=[(x['label'],x['premise_group']) for x in r]
        if ids is None:ids=ref
        assert ref==ids
        a=np.array([x['logits'] for x in r])
        group.append(a[:,0]-a[:,1:].max(1))
    scores.append(group)
scores=np.array(scores)
truth=np.array([x[0]==0 for x in ids])
groups,idx=np.unique([x[1] for x in ids],return_inverse=True)
def stat(which,cap,sub):
    j=sub[h[sub]==which]
    return np.array([[rate(a[j],truth[j],cap) for a in pair] for pair in scores]).mean(0)
res=[]
for cap in (.05,.10,.15):
    rng=np.random.default_rng(1007)
    ref=np.array([stat(i,cap,np.arange(len(ids))) for i in (0,1)])
    bs=[]
    for k in range(1500):
        w=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))
        sub=np.repeat(np.arange(len(ids)),w[idx])
        b=np.array([stat(i,cap,sub) for i in (0,1)])
        bs.append(b[:,0]-b[:,1])
    diff=ref[:,0]-ref[:,1];bs=np.array(bs)
    for i in (0,1,2):
        ci=np.quantile(bs[:,i] if i<2 else bs[:,0]-bs[:,1],[.025,.975])
        res.append(dict(cap=cap,cue=str(i) if i<2 else 'gap0-gap1',recall8=ref[i,0] if i<2 else '',recall6=ref[i,1] if i<2 else '',gap=diff[i] if i<2 else diff[0]-diff[1],lo=ci[0],hi=ci[1]))
print(csvtext(res));(HERE/'v8_fpr.csv').write_bytes(csvtext(res).encode())
