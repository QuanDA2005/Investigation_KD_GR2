"""Separate engineering check only. Public NLI weights may have seen these examples."""
import study as g
from study import torch,r,Path,np
import time,tempfile
torch.set_num_threads(4)
base=g.ROOT.parents[1]/'encoder'
path=base/'models/nli-roberta-base'
fit=r.load_rows(base/'cpu_pilot_data','fit')[:128]
val=r.load_rows(base/'cpu_pilot_data','selector_val')[:64]
r.validate_splits(fit,val)
args=r.parse_args(['--project',str(base),'--device','cpu','--batch','4','--accum','1','--max-length','96','--budgets','1','3'])
with tempfile.TemporaryDirectory(dir=g.ROOT) as temp:
    g.OUT=Path(temp)
    m,tok,order,_=r.load_model(path,0,'suffix','cpu')
    ref=r.score_model(m,tok,order,val,args,g.OUT/'ref')
    del m
    for n in ['swap7','swap9']:
        t=time.perf_counter()
        m,tok,order,_=r.load_model(path,0,'suffix','cpu')
        r.apply_mask(m,g.KEEP[n],'full')
        opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=.01)
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        for step in range(3):
            print(r.optimizer_update(m,tok,order,fit,np.array([x['label'] for x in fit]),np.ones(len(fit)),None,opt,scaler,args,2042,step,'full','ce'),flush=True)
        del opt
        pred=r.score_model(m,tok,order,val,args,g.OUT/n)
        z,_,_=r.predict(m,tok,order,val,args,'cpu')
        assert z.argmax(1).tolist()==[x['prediction'] for x in pred]
        x=g.features(m,tok,fit,args);test=g.features(m,tok,val,args)
        zz=g.ridge(x,np.array([x['label'] for x in fit]),test)
        assert np.isfinite(zz).all() and zz.shape==(64,3)
        print(n,'real 8-layer model; 3 CPU updates; 64/64 prediction replay, ridge OK',time.perf_counter()-t,flush=True)
        del m

