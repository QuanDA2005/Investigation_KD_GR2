"""Place beside RECOVERY_V11/run.py. Independent, exploratory paired run only."""
from pathlib import Path
import sys, time, json, zipfile, gc
import run as v
S=12042
ARMS=('kd_more','repair_guard')
N=250
H=Path(__file__).resolve().parent
O=H/'quick_250_s12042'
def train(arm,fit,val,buffers,contract,base):
    folder=O/arm
    folder.mkdir(exist_ok=True)
    file=folder/'done.json'
    if file.exists():
        x=v.read(file)
        v.require(x['contract']==contract and x['arm']==arm and x['sha']==v.filehash(folder/'val.npz') and x['trace']==v.filehash(folder/'history.json'),'old result mismatch')
        with v.np.load(folder/'val.npz',allow_pickle=False) as f:
            return f['z'],f['h'],x,v.read(folder/'history.json')
    model,tok,order,state=v.build('6_kd',S,True)
    opt=v.torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scaler=v.torch.amp.GradScaler('cuda')
    opt.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    v.require(len(opt.state)>0 and all(int(t['step'].item())==1000 for t in opt.state.values()),'optimizer')
    del state
    hist=[]
    v.torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    for i in range(N):
        hist.append(v.update(model,tok,order,opt,scaler,fit,buffers,arm,S,1000+i))
        if i==0 or (i+1)%25==0:
            v.say(arm,i+1,'/',N,'ETA this arm, minutes',round((time.perf_counter()-t)*(N-i-1)/(i+1)/60,2))
    sec=time.perf_counter()-t
    peak=v.torch.cuda.max_memory_allocated()
    z,h=v.infer(model,tok,order,val)
    with v.npout(folder/'val.npz') as out:v.np.savez(out,z=z,h=h)
    v.r.atomic_json(folder/'history.json',hist)
    x=dict(contract=contract,arm=arm,seconds=sec,peak_bytes=peak,sha=v.filehash(folder/'val.npz'),trace=v.filehash(folder/'history.json'),params=sum(t.numel() for t in model.parameters()))
    v.r.atomic_json(file,x)
    return z,h,x,hist

def paired(y,start,b,c):
    return dict(wins=int(((b!=y)&(c==y)).sum()),losses=int(((b==y)&(c!=y)).sum()),
        delta_pp=float(100*((c==y).mean()-(b==y).mean())),
        old_correct_lost_by_kd=int(((start==y)&(b!=y)).sum()),
        old_correct_lost_by_guard=int(((start==y)&(c!=y)).sum()))

def main():
    v.require(H==v.H and (H/'design.py').is_file(),'Put QUICK_V11.py next to run.py')
    v.O=O
    fit,old,val,teacher=v.setup([S])
    np=v.np
    plan=dict(seed=S,arms=list(ARMS),updates=N,endpoint=1000+N,exploratory=True,official_test=False,
        slice_sha=v.digest(val),fit=v.digest(fit),gpu=v.torch.cuda.get_device_name(0),torch=str(v.torch.__version__),numpy=np.__version__,
        code={f:v.filehash(H/f) for f in v.CODE+['QUICK_V11.py']})
    contract=v.sha(json.dumps(plan,sort_keys=True).encode())
    with v.r.study_lock(O):
        lock=O/'plan.json'
        if lock.exists():v.require(v.read(lock)==plan,'Quick plan mismatch')
        else:v.r.atomic_json(lock,plan)
        base={}
        for k,prefix in [('F','F'),('start8','8_kd'),('start6','6_kd')]:
            v.say('Preparing',k)
            if k=='F':
                model,tok,order,_=v.build(prefix,S)
                diff=v.replay(prefix,S,old,model,tok,order)
                z,h=v.infer(model,tok,order,val)
                base[k]=dict(z=z,h=h,train_z=teacher)
                v.r.atomic_json(O/'F.json',dict(max_diff=diff,fit_source='V8 verified cached logits'))
                del model,tok
            else:base[k]=v.cached(prefix,S,fit,old,val,teacher)
            gc.collect()
            v.torch.cuda.empty_cache()
        y=np.array([x['label'] for x in fit],dtype=np.int64)
        w,g=v.arrays(y,base['F'],base['start8'],base['start6'],S)
        v.r.atomic_json(O/'groups.json',g)
        v.say('Fit group counts',g)
        # F features are unused by either arm. Reuse a placeholder of the same shape.
        e=base['start8']['train_h']
        buffers=(y,teacher,e,e,base['start6']['train_h'],w)
        rows=[]; pred={}
        def report(k,step,z,h,meta):
            pred[k]=z.argmax(1)
            rows.append(v.summary(S,k,step,z,h,base,val,meta))
            v.say(k,'accuracy',round(rows[-1]['accuracy'],3),'fixed',rows[-1]['fixed'],'broken',rows[-1]['broken'])
        for k,t in base.items():report(k,0 if k=='F' else 1000,t['z'],t['h'],{})
        draws=None
        for k in ARMS:
            z,h,meta,hist=train(k,fit,val,buffers,contract,base)
            now=[x['draw_sha'] for x in hist]
            v.require(len(now)==N and [x['step'] for x in hist]==list(range(1001,1001+N)) and (draws is None or now==draws),'batch mismatch')
            draws=now
            report(k,1000+N,z,h,meta)
            gc.collect()
            v.torch.cuda.empty_cache()
        delta=paired(np.array([r['label'] for r in val]),pred['start6'],pred['kd_more'],pred['repair_guard'])
        v.say('Exploratory only',delta)
        out=H/f'V11_QUICK_SEND_{time.time_ns()}.zip'
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
            for f in v.CODE+['QUICK_V11.py']:z.write(H/f,'code/'+f)
            for f in ['plan.json','groups.json','F.json',f'8_kd_s{S}.json',f'6_kd_s{S}.json']+[k+'/'+t for k in ARMS for t in ['history.json','done.json']]:z.write(O/f,f)
            z.writestr('summary.csv',v.csvstr(rows))
            z.writestr('paired.json',json.dumps(delta))
            z.writestr('pred.csv',v.csvstr([dict(id=x['id'],label=int(x['label']),**{k:int(zs[i]) for k,zs in pred.items()}) for i,x in enumerate(val)]))
        with zipfile.ZipFile(out) as z:v.require(z.testzip() is None,'ZIP CRC')
        v.say('SEND',out)
if __name__=='__main__':main()
