"""Native per-grid diagnostics and paired 8 vs 6. Consumes outputs, never trains."""
import numpy as np
from design import make
from measure import csvtext
def unpack(rows):
    by={}
    for r in rows:
        if r['readout']!='native':continue
        k=r['model']
        z=by.setdefault(k,[])
        assert int(r['row'])==len(z)
        z.append([float(r[j]) for j in 'CEN'])
    return {k:np.array(z) for k,z in by.items()}
def report(pred,scale=None):
    rows=make()
    y=np.array([x['label'] for x in rows]).reshape(-1,4)
    logs=unpack(pred);table=[];stats=[];pairs=[]
    for name,l in logs.items():
        assert l.shape==(384,3)
        p=l.argmax(1).reshape(-1,4)
        s=(l[:,0]-.5*(l[:,1]+l[:,2])).reshape(-1,4)
        sd=scale[name] if scale is not None else None
        raw=s[:,:2].mean(1)-s[:,2:].mean(1)
        sign=(y[:,0]==0).astype(int)-(y[:,2]==0).astype(int)
        for j,u in enumerate(raw):
            x=rows[4*j]
            table.append(dict(model=name,group=x['group'],family=x['family'],neg=x['neg'],C_dir=sign[j],
                raw_diag_minus_cross=u,C_aligned_I=(u*sign[j]/sd if sign[j] and sd else ''),
                all4=int((p[j]==y[j]).all()),diagonal_correct=int((p[j,:2]==y[j,:2]).sum()),cross_correct=int((p[j,2:]==y[j,2:]).sum())))
        families=np.array([r['family'] for r in rows[::4]]);neg=np.array([r['neg'] for r in rows[::4]])
        for f in ['all','EC']+sorted(set(families)):
            family=families==f if f!='all' else neg>=0
            if f=='EC':family=~np.char.startswith(families,'unknown')
            for h in [-1,0,1]:
                sel=family if h<0 else family&(neg==h)
                def rate(a):return round(100*a.mean(),4) if a.size else ''
                a=p[sel];b=y[sel]
                mask=sel&(sign!=0)
                stats.append(dict(model=name,family=f,neg=h,n=a.size,C=rate(a[b==0]==0),E=rate(a[b==1]==1),N=rate(a[b==2]==2),
                    falseC=rate(a[b!=0]==0),accuracy=rate(a==b),perfect=int((a==b).all(1).sum()),
                    grids=len(a),diag_acc=rate(a[:,:2]==b[:,:2]),cross_acc=rate(a[:,2:]==b[:,2:]),
                    n_with_C=int(mask.sum()),I_C_mean=float(np.mean(raw[mask]*sign[mask])/sd) if sd and mask.any() else ''))
    for seed in [12042,14042,16042]:
        names=[f'{a}_s{seed}' for a in ('12_ce','8_kd','6_kd')]
        if not set(names+['F'])<=set(logs):continue
        for readout in dict.fromkeys(u['readout'] for u in pred):
            def correct(n):
                p=np.array([int(r['pred']) for r in pred if r['model']==n and r['readout']==readout])
                return (p.reshape(-1,4)==y).all(1)
            ref=correct('F')&correct(names[0])
            a,b=map(correct,names[1:])
            for f in ['all']+sorted(set(families)):
                i=families==f if f!='all' else neg>=0
                pairs.append(dict(seed=seed,readout=readout,family=f,grids=int(i.sum()),win8=int((i&a&~b).sum()),
                                  win6=int((i&~a&b).sum()),both=int((i&a&b).sum()),neither=int((i&~a&~b).sum()),
                                  ref_both=int((i&ref).sum()),loss8_on_ref=int((i&ref&~a).sum()),loss6_on_ref=int((i&ref&~b).sum())))
    res={'native_groups.csv':csvtext(table),'native_summary.csv':csvtext(stats)}
    if pairs:res['paired.csv']=csvtext(pairs)
    return res
if __name__=='__main__':
    import csv
    from design import HERE
    for k,s in report(list(csv.DictReader((HERE/'pilot_predictions.csv').open()))).items():
        (HERE/('pilot_'+k)).write_bytes(s.encode())
