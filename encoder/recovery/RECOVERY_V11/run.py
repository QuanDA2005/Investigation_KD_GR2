"""V11. Use the existing GPU venv. No network or official test."""
from contextlib import contextmanager
from pathlib import Path
import sys,os,argparse,hashlib,shutil,zipfile,json,csv,io,gc,time
from design import SEEDS,ARMS,STEPS,fresh,masks,digest,key,require,sha,target_swap
H=Path(__file__).resolve().parent
V=H.parent
O=H/'runs'
OLD=V/'COMPAT_V8/runs_v8'
SRC=V.parent/'studies/clean_selection_ce_v1'
MP=SRC/'warmup_full/model'
def read(p):return json.loads(p.read_bytes())
LOCK=read(H/'inputs.json')
CODE=['run.py','objective.py','design.py','analyze.py','inputs.json','PROTOCOL_VI.md']
os.environ.update(TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',TORCHINDUCTOR_CACHE_DIR=str(H/'torch_cache'))
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def say(*s):print(*s,flush=True)
def oldname(prefix,s):return f'{prefix}_s{s}'
def setup(seeds):
    global r,np,torch,objective
    require(__debug__,'Run without -O')
    require((V/'run_study.py').is_file() and (OLD/'plan.json').is_file(),'Put RECOVERY_V11 beside run_study.py and COMPAT_V8 on the V8 PC')
    plan=read(OLD/'plan.json')
    require(plan==LOCK['plan'],'V8 plan mismatch')
    for f in [V/'run_study.py',V/'study_core.py',*(V/'baseline'/n for n in ('experiment.py','artifact_contract.py','research_core.py'))]:
        require(filehash(f)==plan['code'][f.name],str(f)+' changed since V8')
    sys.path.insert(0,str(V))
    import run_study as r
    import numpy as np
    import torch
    import objective
    torch.set_num_threads(4)
    objective.selftest()
    require(torch.cuda.is_available(),'CUDA unavailable. Use the original GPU environment.')
    say(torch.cuda.get_device_name(0),torch.__version__,'Free disk GiB',round(shutil.disk_usage(H).free/2**30,1))
    fit=r.load_rows(SRC/'data','fit');old=r.load_rows(SRC/'data','selector_val')
    r.validate_splits(fit,old)
    require(dict(source=r.model_digest(MP),fit=digest(fit),selector=digest(old),length=192)==plan['source'],'V8 inputs changed')
    val=fresh(V.parent/'data/mnli_train_0.parquet')
    require(digest(val)==LOCK['slice_sha'],'new slice mismatch')
    seen={key(x['premise']) for x in val}
    require(len(seen)==3000 and not seen.intersection(key(x['premise']) for x in fit+old),'premise leakage')
    with np.load(V/'runs/recovery_v2/teacher_fit.npz',allow_pickle=False) as f:teacher=f['logits']
    require(teacher.shape==(40000,3) and sha(teacher.tobytes())==plan['teacher'],'V8 teacher cache mismatch')
    for s in seeds:
        for prefix in ('6_ce','6_kd','8_kd'):
            k=oldname(prefix,s);folder=OLD/k
            require(filehash(folder/'contract.json')==LOCK['original'][k]['contract'],k+' contract changed')
            done=read(folder/'complete.json')
            require(done['step']==1000 and done['official_test'] is False and (folder/'resume.pt').is_file(),k+' incomplete')
    say('Verified V8, fit',len(fit),'fresh validation',len(val),'scope MNLI train only')
    return fit,old,val,teacher
def cpu_load(p):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(p,map_location='cpu',weights_only=True)
def build(prefix,s,training=False):
    model,tok,order,_=r.load_model(MP,0,'suffix','cpu',checkpointing=training)
    state=None
    if prefix!='F':
        depth=int(prefix[0]);folder=OLD/oldname(prefix,s)
        r.apply_mask(model,list(range(depth)),'full')
        state=cpu_load(folder/'resume.pt')
        c=read(folder/'contract.json')
        require(state['contract']==c and state['step']==1000 and c['keep']==list(range(depth)) and c['seed']==s and prefix==str(depth)+'_'+c['objective'],'source checkpoint mismatch')
        model.load_state_dict(state.pop('model'),strict=True)
        group=state['optimizer']['param_groups'][0]
        require(group['lr']==2e-5 and group['weight_decay']==.01 and state['scaler'],'V8 AdamW/AMP mismatch')
    return model.to('cuda'),tok,order,state if training else None
def forward(model,batch,order):
    hidden=model.roberta(**batch,return_dict=True).last_hidden_state
    return model.classifier(hidden)[:,order].float(),hidden[:,0,:].float()
@contextmanager
def npout(p):
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as stream:yield stream
    tmp.replace(p)
def infer(model,tok,order,rows,bs=8,log=''):
    model.eval();out=[];hs=[]
    with torch.inference_mode():
        for i in range(0,len(rows),bs):
            z,h=forward(model,r.tokenize(tok,rows[i:i+bs],192,'cuda'),order)
            out.append(z.cpu().numpy());hs.append(h.cpu().numpy())
            if log and (i+bs)%4000==0:say(log,i+bs,'/',len(rows))
    z=np.concatenate(out);h=np.concatenate(hs)
    require(z.shape==(len(rows),3) and h.shape==(len(rows),768) and np.isfinite(z).all() and np.isfinite(h).all(),'invalid scores')
    return z,h
def replay(prefix,s,old,model,tok,order):
    k=oldname(prefix,s) if prefix!='F' else '12_ce_s12042'
    file=OLD/k/('step_1000' if prefix!='F' else 'step_0')/'predictions.jsonl'
    require(filehash(file)==LOCK['original'][k]['pred'],'V8 replay reference hash')
    rows=[json.loads(x) for x in file.read_bytes().splitlines()[:32]]
    require([x['id'] for x in rows]==[x['id'] for x in old[:32]],'V8 order')
    z,_=infer(model,tok,order,old[:32],4)
    diff=float(abs(z-np.array([x['logits'] for x in rows])).max())
    require(diff<.01,'V8 replay failed '+str(diff))
    say('Replay',prefix,s,'max diff',diff)
    return diff
def bench(model,tok,order,rows):
    model.eval();ts=[]
    with torch.inference_mode():
        for i in range(60):
            torch.cuda.synchronize();start=time.perf_counter()
            forward(model,r.tokenize(tok,[rows[i]],192,'cuda'),order)
            torch.cuda.synchronize()
            if i>=10:ts.append(1000*(time.perf_counter()-start))
    return dict(p50_ms=float(np.percentile(ts,50)),p95_ms=float(np.percentile(ts,95)),params=sum(v.numel() for v in model.parameters()))
def cached(prefix,s,fit,old,val,teacher):
    k=oldname(prefix,s) if prefix!='F' else 'F'
    path=O/(k+'.npz');info=O/(k+'.json')
    if info.exists():
        require(filehash(path)==read(info)['sha'],'damaged cache '+k)
        with np.load(path,allow_pickle=False) as data:return {key:data[key] for key in data.files}
    start=time.perf_counter()
    model,tok,order,_=build(prefix,s)
    diff=replay(prefix,s,old,model,tok,order)
    metrics=bench(model,tok,order,val)
    z,h=infer(model,tok,order,val)
    pack=dict(z=z,h=h)
    if prefix!='6_ce':
        zf,hf=infer(model,tok,order,fit,8,'cache '+k)
        if prefix=='F':
            require(abs(zf-teacher).max()<.03,'teacher order or scores mismatch')
        pack.update(train_z=zf,train_h=hf.astype(np.float16))
    with npout(path) as out:np.savez(out,**pack)
    r.atomic_json(info,dict(sha=filehash(path),max_diff=diff,seconds=time.perf_counter()-start,**metrics))
    return pack
def torchsave(obj,p):
    tmp=p.with_suffix('.partial.pt')
    torch.save(obj,tmp);tmp.replace(p)
def arrays(y,F,E,A,seed):
    m=masks(y,*[x['train_z'].argmax(1) for x in (F,E,A)],seed)
    raw=np.stack(m[:3],axis=1).astype('float32')
    info=m[3]
    require(info['rescue']>0 and info['protect']>0,'empty fit mask')
    info['masks_sha']=sha(raw.tobytes())
    info['fractions']=raw.mean(0).tolist()
    w=raw/np.maximum(.1,raw.mean(0))
    return w,info
def update(model,tok,order,opt,scaler,fit,buffers,arm,s,step):
    model.train()
    for attempt in range(8):
        torch.manual_seed(s+step);rng=np.random.default_rng(s+step)
        opt.zero_grad(set_to_none=True);stat=[];draw=[]
        for _ in range(8):
            ix=rng.choice(len(fit),size=4,replace=False);draw.extend(ix.tolist())
            b=r.tokenize(tok,[fit[i] for i in ix],192,'cuda',fixed=True)
            y,t,f,e,a,w=[torch.as_tensor(arr[ix],device='cuda') for arr in buffers]
            with torch.autocast('cuda',dtype=torch.float16):
                z,h=forward(model,b,order)
            loss,stats=objective.losses(arm,z,y,t,h,f,e,a,w)
            scaler.scale(loss/8).backward();stat.append(stats)
        scaler.unscale_(opt)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        before=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()>=before:
            record=torch.stack(stat).mean(0).cpu().tolist()
            require(np.isfinite(record).all() and np.isfinite(float(grad)),'nonfinite update')
            return dict(step=step+1,loss=record[0],ce=record[1],kl_T2=record[2],teach=record[3],hold=record[4],grad=float(grad),retry=attempt,draw_sha=sha(np.array(draw,dtype='<i8').tobytes()))
    raise FloatingPointError('AMP overflow repeatedly')

def run_arm(folder,arm,s,fit,val,buffers,contract,smoke=False):
    prefix='6_ce' if arm=='ce_more' else '6_kd'
    model,tok,order,state=build(prefix,s,True)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    active=O/'active.pt'
    history=[];elapsed=0.;peak=0
    if not smoke and active.exists():
        last=cpu_load(active)
        require(last['contract']==contract,'active checkpoint provenance')
        if last['key']==folder.name:
            model.load_state_dict(last.pop('model'),strict=True)
            state=last;history=last['history'];elapsed=last['elapsed'];peak=last['peak']
            require(state['step']==1000+len(history) and len(history)<=STEPS,'bad resume position')
            say('RESUME',folder.name,state['step'])
        else:
            require((O/last['key']/'done.json').is_file(),'another arm pending, resume with original mode')
        del last
    opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
    require(all(int(st['step'].item())==state['step'] for st in opt.state.values()) and len(opt.state)>0,'optimizer position')
    del state
    if smoke:
        x=update(model,tok,order,opt,scaler,fit,buffers,'repair_guard',s,1000)
        say('SMOKE one temporary update, synthetic masks, no save:',x)
        return
    torch.cuda.reset_peak_memory_stats()
    for i in range(len(history),STEPS):
        start=time.perf_counter()
        row=update(model,tok,order,opt,scaler,fit,buffers,arm,s,1000+i)
        elapsed+=time.perf_counter()-start
        history.append(row)
        n=i+1
        if n==1 or n%25==0:
            say(folder.name,'step',1000+n,'/ 2000','loss',round(row['loss'],4),'ETA arm min',round((STEPS-n)*elapsed/n/60,1),'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
        if n%250==0:
            peak=max(peak,torch.cuda.max_memory_allocated())
            if n<STEPS:
                z,_=infer(model,tok,order,val)
                with npout(folder/f'step_{1000+n}.npy') as out:np.save(out,z)
            torchsave(dict(key=folder.name,contract=contract,model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                step=1000+n,history=history,elapsed=elapsed,peak=peak),active)
    torchsave(model.state_dict(),folder/'student.pt')
    z,h=infer(model,tok,order,val)
    with npout(folder/'val.npz') as out:np.savez(out,z=z,h=h)
    stats=bench(model,tok,order,val)
    r.atomic_json(folder/'history.json',history)
    for step in (1250,1500,1750):
        require((folder/f'step_{step}.npy').is_file(),'missing curve')
    files={p.name:filehash(p) for p in folder.iterdir() if p.suffix in ('.npy','.npz','.pt','.json') and 'partial' not in p.name and p.name!='done.json'}
    r.atomic_json(folder/'done.json',dict(contract=contract,arm=arm,seed=s,seconds=elapsed,peak_bytes=peak,files=files,**stats))
def summary(s,arm,step,z,h,base,val,meta):
    y=np.array([x['label'] for x in val]);a=base['start6']['z'].argmax(1);b=z.argmax(1)
    f=base['F']['z'].argmax(1);e=base['start8']['z'].argmax(1)
    lost=(a!=y)&(f==y)&(e==y)
    def cos(u,v):
        return (u*v).sum(1)/np.maximum(1e-10,np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    def avg(v,mask):return float(v[mask].mean()) if mask.any() else None
    metrics=dict(seed=s,arm=arm,step=step,n=len(y),accuracy=float(100*(b==y).mean()),fixed=int(((a!=y)&(b==y)).sum()),
        broken=int(((a==y)&(b!=y)).sum()),lost_F=int(((f==y)&(b!=y)).sum()),R_total=int(lost.sum()),R_saved=int((lost&(b==y)).sum()),
        C_as_N=int(((y==0)&(b==2)).sum()),N_as_C=int(((y==2)&(b==0)).sum()),cos8_lost=None,cos6_kept=None)
    if h is not None:
        metrics.update(cos8_lost=avg(cos(h,base['start8']['h']),lost),cos6_kept=avg(cos(h,base['start6']['h']),a==y))
    metrics.update({k:meta.get(k) for k in ('params','seconds','peak_bytes','p50_ms','p95_ms')})
    return metrics
def csvstr(rs):
    out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rs[0]),lineterminator='\n')
    w.writeheader();w.writerows(rs);return out.getvalue()
def export(slist,record,arrays,ids,labels,manifest):
    dest=H/f'V11_SEND_{len(slist)}seeds_{time.time_ns()}.zip'
    # Export arrays of numeric predictions only. Never package MNLI text or model weights.
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as zz:
        zz.writestr('summary.csv',csvstr(record))
        zz.writestr('manifest.json',json.dumps(dict(manifest,seeds=slist,official_test=False),indent=2))
        zz.writestr('rows.csv',csvstr([dict(id=i,label=y) for i,y in zip(ids,labels)]))
        for s in slist:
            zz.writestr(f'pred_{s}.csv',csvstr([{k:int(v[i]) for k,v in arrays[s].items()} for i in range(len(ids))]))
            zz.write(O/f'groups_{s}.json',f'groups_{s}.json')
            for arm in ARMS:
                for n in ('done.json','history.json'):
                    name=f'{arm}_{s}/{n}';zz.write(O/name,name)
        for file in CODE:zz.write(H/file,'code/'+file)
        for info in O.glob('*.json'):
            if not info.name.startswith('groups_'):zz.write(info,'cache/'+info.name)
    with zipfile.ZipFile(dest) as zz:require(zz.testzip() is None,'ZIP CRC')
    say('SEND',dest)
    from analyze import analyze
    contrasts=analyze(dest)
    r.atomic_json(dest.with_suffix('.contrasts.json'),contrasts)
def main(mode):
    seeds=SEEDS[:1] if mode=='pilot' else SEEDS
    fit,old,val,teacher=setup(seeds)
    y=np.array([x['label'] for x in fit],dtype=np.int64)
    if mode=='check':
        for prefix in ('F','6_ce','6_kd','8_kd'):
            model,tok,order,_=build(prefix,seeds[0])
            replay(prefix,seeds[0],old,model,tok,order)
            del model,tok;gc.collect();torch.cuda.empty_cache()
        rng=np.random.default_rng(3)
        h=rng.standard_normal((64,768)).astype('float32')
        run_arm(None,'repair_guard',seeds[0],fit[:64],val,(y[:64],teacher[:64],h,h,h,np.ones((64,3),dtype='float32')),None,True)
        say('CHECK PASSED. Pilot or All is ready. V8 untouched.')
        return
    with r.study_lock(O):
        plan=dict(code={k:filehash(H/k) for k in CODE},torch=str(torch.__version__),numpy=np.__version__,transformers=r.transformers.__version__,
                 gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,steps=STEPS,arms=list(ARMS),slice_sha=digest(val),fit=digest(fit))
        lock=O/'plan.json'
        if lock.exists():require(read(lock)==plan,'V11 code or settings changed, preserve this run')
        else:r.atomic_json(lock,plan)
        contract=sha(json.dumps(plan,sort_keys=True).encode())
        recs=[];arrays_by_seed={}
        require(shutil.disk_usage(H).free>3*2**30,'Need free space for cache, active checkpoint and final weights')
        F=cached('F',12042,fit,old,val,teacher)
        for ix,s in enumerate(seeds):
            base={'F':F};pred={};arrays_by_seed[s]=pred
            for name,prefix in [('start_ce','6_ce'),('start6','6_kd'),('start8','8_kd')]:
                base[name]=cached(prefix,s,fit,old,val,teacher)
            for name,ref in base.items():
                info=read(O/({'F':'F','start_ce':f'6_ce_s{s}','start6':f'6_kd_s{s}','start8':f'8_kd_s{s}'}[name]+'.json'))
                recs.append(summary(s,name,0 if name=='F' else 1000,ref['z'],ref['h'],base,val,info))
                pred[name]=ref['z'].argmax(1)
            w,group=arrays(y,F,base['start8'],base['start6'],s)
            perm=target_swap(y,base['start6']['train_z'].argmax(1),w[:,0]>0,s)
            group.update(swapped=sum(i!=j for i,j in enumerate(perm)),swap_sha=sha(np.asarray(perm,dtype='<i8').tobytes()))
            r.atomic_json(O/f'groups_{s}.json',group);say('Fit selection',s,group)
            buffers=(y,teacher,F['train_h'],base['start8']['train_h'],base['start6']['train_h'],w)
            draw=None
            for arm in ARMS:
                folder=O/f'{arm}_{s}';folder.mkdir(exist_ok=True);done=folder/'done.json'
                if not done.exists():
                    require(shutil.disk_usage(H).free>2.6*2**30,'Not enough disk space, free space then resume')
                    buf=buffers if arm!='swap_guard' else (*buffers[:3],buffers[3][perm],*buffers[4:])
                    run_arm(folder,arm,s,fit,val,buf,contract)
                    del buf
                    gc.collect();torch.cuda.empty_cache()
                meta=read(done)
                require(meta['contract']==contract and meta['arm']==arm and meta['seed']==s and all(filehash(folder/n)==h for n,h in meta['files'].items()),'completed run changed')
                trace=read(folder/'history.json')
                seq=[q['draw_sha'] for q in trace]
                require(len(seq)==STEPS and (draw is None or draw==seq),'batch order mismatch')
                draw=seq
                for step in (1250,1500,1750):
                    z=np.load(folder/f'step_{step}.npy',allow_pickle=False)
                    recs.append(summary(s,arm,step,z,None,base,val,{}))
                    pred[arm+'_'+str(step)]=z.argmax(1)
                with np.load(folder/'val.npz',allow_pickle=False) as data:
                    recs.append(summary(s,arm,2000,data['z'],data['h'],base,val,meta))
                    pred[arm]=data['z'].argmax(1)
                say('DONE',s,arm,'seconds training',round(meta['seconds']))
            export(list(seeds[:ix+1]),recs,arrays_by_seed,[x['id'] for x in val],[x['label'] for x in val],plan)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','pilot','all'])
    main(ap.parse_args().mode)

