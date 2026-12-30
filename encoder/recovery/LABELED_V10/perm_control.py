"""Sensitivity to grid-level label shuffling. Descriptive, not a formal randomization test."""
import numpy as np
from design import make,HERE
from measure import csvtext
def controls(name,features,reps=100):
    rows=make();y=np.array([r['label'] for r in rows]);f=np.array([r['family'] for r in rows])
    res=[]
    for tag,sl in [('logits',slice(0,3)),('cls',slice(3,771)),('tanh',slice(771,None))]:
        out=np.zeros((len(y),reps+1,3));rng=np.random.default_rng(204)
        for fam in sorted(set(f)):
            train=f!=fam
            x=features[train,sl].astype(float);t=features[~train,sl].astype(float)
            t-=x.mean(0);x-=x.mean(0)
            g=x@x.T;lam=max(.01*np.trace(g)/min(x.shape),1e-9)
            smoother=np.linalg.solve(g+lam*np.eye(len(x)),x@t.T).T
            a=y[train].reshape(-1,4)
            shuffled=np.stack([a]+[rng.permutation(a,axis=0) for i in range(reps)],axis=0)
            target=np.eye(3)[shuffled.reshape(reps+1,-1).T].reshape(len(x),-1)
            mu=target.mean(0)
            out[~train]=(smoother@(target-mu)+mu).reshape(len(t),reps+1,3)
        ok=out.argmax(2)==y[:,None]
        for metric,v in [('accuracy',100*ok.mean(0)),('perfect',ok.reshape(-1,4,reps+1).all(1).sum(0))]:
            lo,hi=np.quantile(v[1:],[.025,.975])
            res.append(dict(model=name,feature=tag,metric=metric,lofo=float(v[0]),shuffles=reps,mean=float(v[1:].mean()),q025=lo,q975=hi))
    return res
if __name__=='__main__':
    rows=[]
    for k,names in [('public',['public_cut6','public_cut8','public12']),('old_ce',['legacy8_CE']),('old_kd',['legacy8_KD'])]:
        x=np.load(HERE/('local_'+k+'.npz'),allow_pickle=False)['features']
        for j,name in enumerate(names):rows.extend(controls(name,x[:,j]))
    (HERE/'shuffles.csv').write_bytes(csvtext(rows).encode())
    print(csvtext(rows[:18]))
