"""Offline V10 for the existing V8 project. Never import code from returned ZIPs."""
import os,sys,io,time,argparse,hashlib,json,zipfile
from pathlib import Path
from design import HERE,make,verify,digest,dump
def require(ok,reason):
    if not ok:raise RuntimeError(str(reason))
def read(f):return json.loads(f.read_bytes())
def main(mode):
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import numpy as np
    from measure import evaluate,csvtext
    v=HERE.parent;sys.path.insert(0,str(v))
    import run_study as r
    torch=r.torch;torch.set_num_threads(4)
    runs=v/'COMPAT_V8'/'runs_v8'
    src=v.parent/'studies'/'clean_selection_ce_v1'
    mp=src/'warmup_full/model'
    grids=make();require(verify(grids),'bad labels')
    require(digest(grids)=='e9914262bdbffd555f91045bb969ed78ac6e38fc555b5d48b4d36be6b6d0c44c' and dump(grids)==(HERE/'grids.jsonl').read_bytes(),'changed grid')
    plan=read(runs/'plan.json')
    require(plan['source']==read(v/'COMPAT_V8/v2_lock.json')['inputs'],'wrong V8 plan')
    require(plan['source']['selector']=='605f4dd9d8fdd001bb881428e29a0a0a0a316107f403f64b687e50f96a5ce4e3','selector')
    for f in [v/'run_study.py',v/'study_core.py',v/'baseline/experiment.py',v/'baseline/research_core.py',v/'baseline/artifact_contract.py']:
        require(r.file_digest(f)==plan['code'][f.name],f)
    xs=r.load_rows(src/'data','selector_val');train=r.load_rows(src/'data','fit')
    require(r.rows_digest(xs)==plan['source']['selector'] and r.rows_digest(train)==plan['source']['fit'] and r.model_digest(mp)==plan['source']['source'],'input digest')
    import re
    norm=lambda x:re.sub(r'\s+',' ',x.strip().lower())
    seen={norm(x['premise']) for x in grids}
    require(not seen.intersection(norm(x['premise']) for x in train+xs),'premise overlap')
    # Separate fixed readout trained on natural fit examples only. No hyperparameter search.
    ranked=sorted(train,key=lambda x:hashlib.sha256(('v10:'+x['id']).encode()).digest())
    fit=[x for y in range(3) for x in [u for u in ranked if u['label']==y][:256]]
    require(len(fit)==768,'fit size')
    names=['F']+[a+'_s'+str(s) for s in ([12042] if mode=='pilot' else [12042,14042,16042]) for a in ('12_ce','8_kd','6_kd')]
    for name in names[1:]:
        path=runs/name
        for f in ['resume.pt','complete.json','contract.json','step_1000/predictions.jsonl','step_1000/metrics.json']:
            require((path/f).is_file(),path/f)
        require(read(path/'complete.json')['step']==1000,'incomplete')
    require(torch.cuda.is_available(),'CUDA unavailable')
    print('CHECK OK',torch.cuda.get_device_name(0),len(grids),'labeled pairs',flush=True)
    if mode=='check':return
    start=time.perf_counter()
    meta=dict(mode=mode,models={},official_test=False,selector=plan['source']['selector'],grid_sha=digest(grids),
              fit_probe_sha=r.rows_digest(fit),versions=[str(torch.__version__),str(r.transformers.__version__),str(np.__version__)])
    from perm_control import controls
    stats=[];predictions=[];scale={};null=[]
    for name in names:
        print('Reading',name,flush=True)
        model,tok,order,_=r.load_model(mp,0,'suffix','cpu')
        if name!='F':
            path=runs/name;depth=int(name.split('_')[0])
            r.apply_mask(model,list(range(depth)),'full')
            contract=read(path/'contract.json')
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                state=torch.load(path/'resume.pt',map_location='cpu',weights_only=True)
            require(state['step']==1000 and state['contract']==contract and contract['selector']==plan['source']['selector'] and
                    contract['initializer']==plan['source']['source'] and contract['keep']==list(range(depth)) and
                    name==f"{depth}_{contract['objective']}_s{contract['seed']}",'checkpoint contract')
            model.load_state_dict(state['model'],strict=True);del state
        else:path=runs/'12_ce_s12042'
        step=path/('step_0' if name=='F' else 'step_1000')
        require(r.file_digest(step/'predictions.jsonl')==read(step/'metrics.json')['predictions_sha256'],'prediction digest')
        orig=[json.loads(x) for x in (step/'predictions.jsonl').read_bytes().splitlines()]
        require([x['id'] for x in orig]==[x['id'] for x in xs],'selector order')
        scale[name]=float(np.std([u['logits'][0]-.5*(u['logits'][1]+u['logits'][2]) for u in orig]))
        require(scale[name]>1e-6,'bad scale')
        model.to('cuda').eval()
        def infer(data,bs):
            buf=[]
            with torch.inference_mode():
                for k in range(0,len(data),bs):
                    batch=r.tokenize(tok,data[k:k+bs],192,'cuda')
                    hidden=model.roberta(**batch,return_dict=True).last_hidden_state
                    cls=hidden[:,0,:]
                    mid=torch.tanh(model.classifier.dense(cls))
                    log=model.classifier.out_proj(mid)[:,order]
                    buf.append(torch.cat([log,cls,mid],dim=1).float().cpu().numpy())
            return np.concatenate(buf)
        diff=float(abs(infer(xs[:32],4)[:,:3]-np.array([x['logits'] for x in orig[:32]])).max())
        require(diff<.01,'replay drift')
        require(max(len(tok(x['premise'],x['hypothesis'])['input_ids']) for x in grids)<=192,'truncated grid')
        grid_x=infer(grids,8);natural=infer(fit,8)
        require(np.isfinite(grid_x).all() and np.isfinite(natural).all(),'NaN')
        st,pr=evaluate(name,grids,grid_x,(natural,np.array([x['label'] for x in fit])))
        null.extend(controls(name,grid_x))
        stats.extend(st);predictions.extend(pr)
        meta['models'][name]=dict(max_diff_32=diff,seconds_elapsed=time.perf_counter()-start)
        print(name,[(u['readout'],u['perfect']) for u in st if u['family']=='all' and u['neg']==-1],flush=True)
        del model;torch.cuda.empty_cache()
    meta['seconds']=time.perf_counter()-start
    meta['selector_scale']=scale
    from diagnose import report
    extra=report(predictions,scale)
    extra['shuffles.csv']=csvtext(null)
    dest=HERE/f'V10_SEND_{mode}_{time.time_ns()}.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as out:
        out.writestr('metrics.csv',csvtext(stats));out.writestr('predictions.csv',csvtext(predictions))
        out.writestr('meta.json',json.dumps(meta,indent=2))
        for k,s in extra.items():out.writestr(k,s)
        for f in ('design.py','pc.py','diagnose.py','measure.py','perm_control.py','grids.jsonl'):out.write(HERE/f,f)
    with zipfile.ZipFile(dest) as out:require(out.testzip() is None,'bad output')
    print('SEND',dest,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','pilot','all']);main(p.parse_args().mode)
