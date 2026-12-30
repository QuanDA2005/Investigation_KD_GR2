"""Inference and diagnostic readouts only. All arrays use C, E, N order."""
import numpy as np
import io,csv
from design import make,verify,digest
def csvtext(rows):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return f.getvalue()
def ridge(train,test,y):
    # Center features + fit intercept. Fixed ridge coefficient 0.01*trace(XX')/d_eff.
    x=train.astype('float64');t=test.astype('float64')
    center=x.mean(0);x=x-center;t=t-center
    g=x@x.T;lam=max(.01*np.trace(g)/min(x.shape),1e-9)
    target=np.eye(3)[y];mu=target.mean(0)
    coef=np.linalg.solve(g+lam*np.eye(len(x)),target-mu)
    return (t@x.T)@coef+mu
def metrics(logits,rows):
    truth=np.array([r['label'] for r in rows])
    pred=logits.argmax(1);ok=pred==truth
    other=logits.copy();other[np.arange(len(rows)),truth]=-np.inf
    margin=logits[np.arange(len(rows)),truth]-other.max(1)
    # A ranking check uses only the two labels that occur in each grid, never for training.
    m=logits.reshape(-1,4,3)
    y=truth.reshape(-1,4)
    u=np.arange(len(m))
    delta=m[u,:,y[:,0]]-m[u,:,y[:,2]]
    signed=delta[:,:2].mean(1)-delta[:,2:].mean(1)
    assert np.isfinite(logits).all()
    return dict(n=len(rows),correct=int(ok.sum()),accuracy=round(100*ok.mean(),4),grids=len(m),
                perfect=int(ok.reshape(-1,4).all(1).sum()),all4_pct=round(100*ok.reshape(-1,4).all(1).mean(),4),
                positive_direction_pct=round(100*(signed>0).mean(),4),mean_true_margin=round(float(margin.mean()),5))
def evaluate(name,rows,features,fit=None):
    assert verify(rows)
    assert features.shape==(len(rows),1539)
    family=np.array([r['family'] for r in rows]);families=sorted(set(family))
    neg=np.array([r['neg'] for r in rows])
    y=np.array([r['label'] for r in rows])
    # Control permutes entire grids, maintaining the count and layout of labels in training only.
    ans={'native':features[:,:3]}
    for tag,sl in [('logits',slice(0,3)),('cls',slice(3,771)),('tanh',slice(771,None))]:
        x=features[:,sl]
        if fit is not None:
            a,b=fit;ans['fit_'+tag]=ridge(a[:,sl],x,b)
        for ctl in [False,True]:
            o=np.zeros((len(rows),3));rng=np.random.default_rng(204)
            for f in families:
                test=family==f;train=~test
                yy=y[train]
                if ctl:yy=rng.permutation(yy.reshape(-1,4),axis=0).ravel()
                o[test]=ridge(x[train],x[test],yy)
            ans[('perm_' if ctl else 'lofo_')+tag]=o
    detail=[];stats=[]
    for readout,logits in ans.items():
        for f in ['all','EC','neutral_controls']+families:
            mask=~np.char.startswith(family,'unknown') if f=='EC' else np.char.startswith(family,'unknown') if f=='neutral_controls' else family==f if f!='all' else np.ones(len(rows),bool)
            for h in [-1,0,1]:
                idx=mask if h==-1 else mask&(neg==h)
                stats.append(dict(model=name,readout=readout,family=f,neg=h,**metrics(logits[idx], [row for row,keep in zip(rows,idx) if keep])))
        for j,row in enumerate(rows):
            detail.append(dict(model=name,readout=readout,row=j,group=row['group'],label=int(y[j]),pred=int(logits[j].argmax()),C=float(logits[j,0]),E=float(logits[j,1]),N=float(logits[j,2])))
    return stats,detail
if __name__=='__main__':
    from design import HERE
    total=[];pred=[]
    for k,names in [('public',['public_cut6','public_cut8','public12']),('old_ce',['legacy8_CE']),('old_kd',['legacy8_KD'])]:
        file=HERE/('local_'+k+'.npz')
        if not file.exists():print('Pending',k);continue
        with np.load(file,allow_pickle=False) as data:
            assert data['sha'].item()==digest(make())
            for j,n in enumerate(names):
                st,de=evaluate(n,make(),data['features'][:,j])
                for r in st:
                    if r['neg']==-1 and r['family']=='all':print(n,r['readout'],r['correct'],r['accuracy'],r['perfect'],r['positive_direction_pct'])
                total+=st;pred+=de
    if total:
        (HERE/'pilot_metrics.csv').write_text(csvtext(total),encoding='utf8')
        (HERE/'pilot_predictions.csv').write_text(csvtext(pred),encoding='utf8')
