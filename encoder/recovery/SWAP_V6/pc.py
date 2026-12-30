"""Fit-only candidate generation, with direct validation and a fixed classifier ablation.
Download-free. Needs existing GR2 v2 + REP_V3. Run with --help for modes."""
from swap import *
import shutil
OUT=H/'pc6'
def choose(z,y):
    linear,paired,cross=score(z,y)
    return {n:[name(p) for p in choices(d)[:3]] for n,d in [('independent',linear),('matched',paired)]}
def bind(path,d):
    if path.exists():need(d==read(path),'Changed '+str(path))
    else:r.atomic_json(path,d)
def generate(src,fit,args,root,a=1024,b=1024):
    u,w=pick(fit,a,b)
    bind(root/'split.json',dict(learn=r.rows_digest(u),rank=r.rows_digest(w),n=[a,b]))
    y=np.eye(3)[[x['label'] for x in w]]
    model,tok,order,_=r.load_model(src,0,'suffix',args.device)
    layers=list(model.roberta.encoder.layer)
    need(len(layers)==12,'Need 12 blocks')
    model.eval()
    z={'old':{},'repaired':{}}
    t=time.perf_counter()
    @torch.no_grad()
    def one(k):
        target=root/'probes'/(show(k)+'.json')
        if not target.exists():
            start=time.perf_counter()
            model.roberta.encoder.layer=torch.nn.ModuleList([layers[i] for i in k])
            model.config.num_hidden_layers=len(k)
            feats=[];probs=[]
            data=u+w
            for j in range(0,len(data),args.batch):
                token=r.tokenize(tok,data[j:j+args.batch],args.max_length,args.device)
                h=model.roberta(**token).last_hidden_state
                feats.append(h[:,0].float().cpu().numpy())
                probs.append(model.classifier(h)[:,order].float().softmax(1).cpu().numpy())
            xx=np.concatenate(feats)
            pred=ridge(xx[:a],[row['label'] for row in u],xx[a:])
            r.atomic_json(target,dict(old=np.concatenate(probs)[a:].tolist(),repaired=pred.tolist(),sec=time.perf_counter()-start))
        item=read(target)
        for n in z:
            q=np.array(item[n])
            need(q.shape==(b,3) and np.isfinite(q).all(),'bad probe')
            z[n][k]=q
        print('fit-only',len(z['old']),show(k),round(time.perf_counter()-t,1),'s',flush=True)
    for k in keys():one(k)
    short={n:choose(vv,y) for n,vv in z.items()}
    bind(root/'shortlist.json',short)
    print('Locked 3 per rule',short,flush=True)
    mapping={name(p):both(*p) for p in pairs}
    proposals=sorted({k for vv in short.values() for lst in vv.values() for k in lst})
    for k in proposals:one(mapping[k])
    selected={}
    for branch in short:
        for rule,lst in short[branch].items():
            values={'suffix':loss(z[branch][base],y)}
            for k in lst:values[k]=loss(z[branch][mapping[k]],y)
            selected[branch+'_'+rule]=min(values,key=values.get)
    bind(root/'decision.json',selected)
    print('Locked mask choices',selected,flush=True)
    for k in sorted(set(mapping)-set(proposals)):one(mapping[k])
    result={n:summarize(vv,y,short[n],*score(vv,y)) for n,vv in z.items()}
    for n in z:
        for key in ['matched','independent']:
            need(result[n]['rules'][key]['selected']==selected[n+'_'+key],'decision mismatch')
    # Common endpoint for all shortlists: actual repaired-probe loss.
    actual=result['repaired']['by_pair']
    common={}
    for n in z:
        for rule,lst in short[n].items():
            best=min(actual[p]['actual'] for p in lst)
            common[n+'_'+rule]=dict(best_three_loss=best,regret=best-result['repaired']['oracle'])
    result['common_endpoint']=common
    bind(root/'audit.json',result)
    print('Top 3 regret on repaired probe, lower better',common,flush=True)
    return selected
def payload(root):
    selected=read(root/'decision.json')
    mapping={name(p):both(*p) for p in pairs}
    mapping['suffix']=base
    return {k:list(mapping[k]) for k in sorted(set(selected.values())|{'suffix'})}
def confirm(args,src,fit,val,ref,root,seeds):
    masks=payload(root)
    need(len(masks)<=5 and all(len(k)==8 for k in masks.values()),'bad selected set')
    print('Matched CE runs per seed',len(masks),flush=True)
    for seed in seeds:
        for name_,mask in masks.items():
            d=root/'train'/f'{name_}_s{seed}'
            if args.device=='cuda' and not (d/'complete.json').exists():
                need(shutil.disk_usage(root).free>3*1024**3,'need more disk space')
            r.train_run(args,src,fit,val,ref,np.ones(len(fit),dtype='float32'),None,mask,'full','ce',seed,d)
            rec=read(d/'complete.json')
            need(rec['step']==args.budgets[-1],'incomplete')
            saved={}
            for step in [0]+args.budgets:
                rows=r.complete_predictions(d/('step_'+str(step)))
                need(len(rows)==len(ref) and all(a['id']==b['id'] and a['label']==b['label'] for a,b in zip(rows,ref)),'unmatched')
                saved[str(step)]=[int(x['prediction']==x['label']) for x in rows]
            bind(root/'outcome'/f'{name_}_{seed}.json',dict(mask=mask,seed=seed,correct=saved,seconds=rec['training_seconds'],peak=rec['peak_cuda_bytes']))
        report(root,seeds,args.budgets[-1])
        export(root)
def report(root,seeds,last):
    masks=payload(root)
    completed=[s for s in seeds if all((root/'outcome'/f'{m}_{s}.json').exists() for m in masks)]
    if not completed:return
    out={}
    for m in masks:
        out[m]=[100*float(np.mean(read(root/'outcome'/f'{m}_{s}.json')['correct'][str(last)])) for s in completed]
    wins={'fixed':'suffix',**read(root/'decision.json')}
    d={k:dict(mask=m,per_seed=out[m],mean=float(np.mean(out[m]))) for k,m in wins.items()}
    r.atomic_json(root/'accuracy.json',dict(split='previously used selector_val, exploratory only',seeds=completed,rules=d))
    print(d,flush=True)
def export(root):
    dest=H/f'SWAP_SEND_{time.time_ns()}.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob('*.json'):
            if 'probes' in p.parts or 'partial' in p.name:continue
            if 'train' in p.parts and p.name not in ('contract.json','complete.json','metrics.json'):continue
            z.write(p,p.relative_to(root))
        for f in [H/'swap.py',H/'pc.py']:z.write(f,f.name)
    print('SEND',dest,flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','screen','first','all','export'])
    stage=parser.parse_args().stage
    with r.study_lock(OUT):
        if stage=='export':export(OUT);return
        torch.set_num_threads(4)
        args=r.parse_args(['--project',str(V.parent)])
        v.OUT=OUT
        src,fit,val,ref=v.prerequisites(args)
        bind(OUT/'config.json',dict(source=r.model_digest(src),fit=r.rows_digest(fit),selector=r.rows_digest(val),batch=args.batch,
             length=args.max_length,torch=str(torch.__version__),transformers=r.transformers.__version__,seeds=[6042,8042],official_test=False,
             code={f.name:r.file_digest(f) for f in [H/'pc.py',H/'swap.py',V/'REP_V3'/'run_rep.py',V/'run_study.py',V/'study_core.py']}))
        print('CHECK OK. Free GiB',round(shutil.disk_usage(OUT).free/2**30,1),flush=True)
        if stage=='check':return
        if not (OUT/'audit.json').is_file():generate(src,fit,args,OUT)
        export(OUT)
        if stage=='screen':return
        if len(payload(OUT))==1:
            print('All methods stayed at suffix. No distinct candidate. Stop here.');return
        confirm(args,src,fit,val,ref,OUT,[6042] if stage=='first' else [6042,8042])
if __name__=='__main__':main()

