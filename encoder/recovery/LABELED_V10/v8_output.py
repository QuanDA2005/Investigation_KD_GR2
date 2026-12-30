"""Secondary diagnostic on pre-existing V8 selector logits only, grouped out-of-fold."""
import numpy as np,hashlib,zipfile,io,json
from design import HERE
from measure import csvtext
folder=HERE.parent/'COMPAT_V8'/'RESULTS_1798561958532516900'
f=folder/'COMPAT_SEND_3seeds_1798561958532516900.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(f.read_bytes())=='4bfc69d3cddb2d52dd7099abd9db5ffc0b68eb224fe5028f1bf09348bb60ba3e'
z=zipfile.ZipFile(f)
import csv
features=list(csv.DictReader((HERE.parent/'MECHANISM_V9'/'text_features.csv').open(encoding='utf-8-sig')))
rows=[];raw=[]
def mapping(x,y,t,kind):
    # CE averaged per example + 0.01/2 ||delta||² around original mapping.
    if kind=='identity':return t
    a=np.column_stack([x,np.ones(len(x))]);b=np.column_stack([t,np.ones(len(t))])
    w=np.zeros((4,3))
    # conservative Lipschitz bound for multinomial softmax
    lr=1/(.5*np.linalg.norm((a.T@a)/len(x),ord=2)+.01)
    for _ in range(4000):
        log=x+a@w
        p=np.exp(log-log.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        grad=a.T@(p-np.eye(3)[y])/len(y)+.01*w
        if kind=='bias':grad[:3]=0
        w-=lr*grad
        if np.linalg.norm(grad)<1e-7: break
    return t+b@w
for seed in (12042,14042,16042):
    for model in ['12_ce','8_kd','6_kd']:
        path=f'{model}_s{seed}/step_1000/'
        buf=z.read(path+'predictions.jsonl');meta=json.loads(z.read(path+'metrics.json'))
        assert sha(buf)==meta['predictions_sha256'] and meta['split']=='selector_val'
        r=[json.loads(x) for x in buf.splitlines()]
        assert [x['id'] for x in r]==[x['id'] for x in features] and len(r)==2000
        folds=np.array([int(sha(('v10_oof_'+x['premise_group']).encode())[:12],16)%5 for x in r])
        assert np.bincount(folds).min()>=250
        x=np.array([a['logits'] for a in r]);x-=x.mean(1,keepdims=True)
        y=np.array([a['label'] for a in r]);h=np.array([int(a['neg_h']) for a in features])
        for kind in ['identity','bias','affine']:
            o=np.zeros_like(x)
            for k in range(5):
                sel=folds==k
                o[sel]=mapping(x[~sel],y[~sel],x[sel],kind)
            hit=o.argmax(1)==y
            rows.append(dict(seed=seed,model=model,method=kind,acc=100*hit.mean(),
                C0=100*hit[(y==0)&(h==0)].mean(),C1=100*hit[(y==0)&(h==1)].mean(),
                falseC=100*(o.argmax(1)[y!=0]==0).mean(),nll=(np.logaddexp.reduce(o,axis=1)-o[np.arange(len(y)),y]).mean()))
for model in ['12_ce','8_kd','6_kd']:
    for kind in ['identity','bias','affine']:
        mean={f:float(np.mean([x[f] for x in rows if x['model']==model and x['method']==kind])) for f in ['acc','C0','C1','falseC','nll']}
        print(model,kind,*[round(v,4) for v in mean.values()])
        raw.append(dict(seed='mean',model=model,method=kind,**mean))
(HERE/'v8_readout.csv').write_text(csvtext(rows+raw),encoding='utf8')
