"""Place beside QUICK_V11.py. Paired, exploratory extension. No network."""
from pathlib import Path
import sys,json,time,zipfile,gc
import QUICK_V11 as q
import run as v
import numpy as np
import torch
import objective
H=Path(__file__).resolve().parent
normal=objective.losses
arms=('kd_more','repair_guard','pair','mean_pair')

def custom(arm,logits,y,t,h,h12,h8,h0,weights):
    if arm in arms[:2]:return normal(arm,logits,y,t,h,h12,h8,h0,weights)
    v.require(arm in arms[2:],'arm')
    # For pair arms only, h12 is a 3-column buffer [old guess, A gap, mean A gap].
    loss,stats=normal('repair_guard',logits,y,t,h,h12,h8,h0,weights)
    idx=h12[:,0].long()
    goal=h12[:,1 if arm=='pair' else 2].detach().float()
    prob=logits.float().softmax(1)
    gap=prob.gather(1,y[:,None]).flatten()-prob.gather(1,idx[:,None]).flatten()
    extra=(weights[:,0].detach()*torch.relu(goal-gap).square()).mean()
    total=loss+.5*extra
    return total,torch.cat((total.detach().reshape(1),stats[1:],extra.detach().reshape(1)))
def test():
    y=torch.tensor([0,1,2]);z=torch.zeros(3,3,requires_grad=True)
    b=torch.tensor([[1.,.6,.4],[0.,.2,.4],[2.,0.,.4]])
    h=torch.ones(3,4);w=torch.tensor([[1.,0.,0.],[0.,0.,0.],[0.,1.,0.]])
    args=(z,y,z.detach(),h,b,h,h,w)
    ref=custom('repair_guard',*args)[0]
    for k,val in [('pair',.6),('mean_pair',.4)]:
        diff=custom(k,*args)[0]-ref
        assert abs(diff.item()-.5*val**2/3)<1e-6
        g=torch.autograd.grad(diff,z,retain_graph=True)[0]
        assert g[0,0]<0 and g[0,1]>0 and g[1:].abs().max()<1e-7
    print('Pair gradient checks passed',flush=True)

def one(s):
    q.S=s
    q.O=v.O=O=H/f'final_pair_s{s}'
    objective.losses=normal
    fit,old,val,teacher=v.setup([s])
    objective.losses=custom
    plan=dict(seed=s,arms=list(arms),updates=250,endpoint=1250,exploratory=True,official_test=False,
        slice_sha=v.digest(val),fit=v.digest(fit),gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),numpy=np.__version__,
        code={f:v.filehash(H/f) for f in v.CODE+['QUICK_V11.py','FINAL_PAIR.py']})
    contract=v.sha(json.dumps(plan,sort_keys=True).encode())
    with v.r.study_lock(O):
        lock=O/'plan.json'
        if lock.exists():v.require(v.read(lock)==plan,'plan mismatch')
        else:v.r.atomic_json(lock,plan)
        base={}
        for k,prefix in [('F','F'),('start8','8_kd'),('start6','6_kd')]:
            v.say('Preparing',k,s)
            if k=='F':
                model,tok,order,_=v.build(prefix,s)
                diff=v.replay(prefix,s,old,model,tok,order)
                z,h=v.infer(model,tok,order,val)
                base[k]=dict(z=z,h=h,train_z=teacher)
                v.r.atomic_json(O/'F.json',dict(max_diff=diff,fit_source='V8 logits'))
                del model,tok
            else:
                root=H/'quick_250_s12042'
                if s==12042 and (root/'plan.json').exists() and (root/f'{prefix}_s{s}.json').exists():
                    oldplan=v.read(root/'plan.json')
                    v.require(all(plan[k]==oldplan[k] for k in ['slice_sha','fit','gpu','torch','numpy']) and all(plan['code'][k]==x for k,x in oldplan['code'].items()),'incompatible Quick run')
                    v.O=root
                    try:base[k]=v.cached(prefix,s,fit,old,val,teacher)
                    finally:v.O=O
                    v.r.atomic_json(O/f'{prefix}_s{s}.json',v.read(root/f'{prefix}_s{s}.json'))
                else:base[k]=v.cached(prefix,s,fit,old,val,teacher)
            gc.collect();torch.cuda.empty_cache()
        y=np.array([x['label'] for x in fit],dtype=np.int64)
        w,g=v.arrays(y,base['F'],base['start8'],base['start6'],s)
        neg=base['start6']['train_z'].argmax(1)
        pr=torch.from_numpy(base['start8']['train_z']).float().softmax(1).numpy()
        ix=np.arange(len(y));gap=pr[ix,y]-pr[ix,neg]
        eligible=w[:,0]>0
        mu=float(gap[eligible].mean())
        v.require(np.isfinite(mu) and 0<mu<=1 and gap[eligible].min()>=0,'gap error')
        pair=np.column_stack([neg,gap,np.full(len(y),mu)]).astype('float32')
        g['fit_gap_mean']=mu
        v.r.atomic_json(O/'groups.json',g)
        buffers=(y,teacher,pair,base['start8']['train_h'],base['start6']['train_h'],w)
        rows=[];pred={}
        def report(k,step,z,h,meta):
            pred[k]=z.argmax(1)
            rows.append(v.summary(s,k,step,z,h,base,val,meta))
            v.say(k,'acc',round(rows[-1]['accuracy'],3),'fixed',rows[-1]['fixed'],'broken',rows[-1]['broken'])
        for k,t in base.items():report(k,0 if k=='F' else 1000,t['z'],t['h'],{})
        draws=None
        for k in arms:
            z,h,meta,hist=q.train(k,fit,val,buffers,contract,base)
            now=[x['draw_sha'] for x in hist]
            v.require(len(now)==250 and [x['step'] for x in hist]==list(range(1001,1251)) and (draws is None or now==draws),'batch mismatch')
            draws=now
            report(k,1250,z,h,meta)
            gc.collect();torch.cuda.empty_cache()
            keys=[key for key in arms if key in pred]
            packed=[dict(id=x['id'],label=int(x['label']),**{key:int(zs[i]) for key,zs in pred.items()}) for i,x in enumerate(val)]
            for name,records in [('summary',rows),('pred',packed)]:
                (O/(name+'.csv')).write_bytes(v.csvstr(records).encode())
        return O
def main():
    test()
    folders=[]
    for s in (14042,16042,12042):
        folders.append(one(s))
        out=H/f'FINAL_SEND_{len(folders)}seeds_{time.time_ns()}.zip'
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
            for f in v.CODE+['QUICK_V11.py','FINAL_PAIR.py']:z.write(H/f,'code/'+f)
            for folder in folders:
                for pattern in ['*.json','*.csv','*/history.json','*/done.json']:
                    for f in folder.glob(pattern):z.write(f,f.relative_to(H).as_posix())
        with zipfile.ZipFile(out) as z:v.require(z.testzip() is None,'ZIP')
        v.say('SEND',out)
if __name__=='__main__':main()
