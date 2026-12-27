"""Offline follow-up for the specific GR2 recovery_v2 export."""
import argparse, csv, hashlib, json, os, sys, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent
OUT = ROOT/'out'
OLD = V2/'runs'/'recovery_v2'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(V2))
import run_study as r
import numpy as np
import torch
import torch.nn.functional as F
from audit_logits import auc,margin

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

LOCK=read(ROOT/'v2_lock.json')
MASKS={'full12':list(range(12)), **{k:r.candidate_masks()[k] for k in ('suffix','even')}}

def need(ok,msg):
    if not ok: raise ValueError(str(msg))

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def cached(rel):
    p=OLD/rel
    rows=r.complete_predictions(p)
    need(rows and read(p/'metrics.json')['predictions_sha256']==LOCK['predictions'][rel+'/metrics.json'],p)
    return rows

def checkpoint(model,folder,steps,frozen=False):
    contract=read(folder/'contract.json')
    need(read(folder/'complete.json')['step']==steps,folder)
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state=torch.load(folder/'resume.pt',weights_only=True,map_location='cpu',mmap=True)
    need(state['step']==steps and state['contract']==contract,'Checkpoint mismatch '+str(folder))
    if frozen:
        old=model.state_dict()
        need(all(torch.equal(old[k],v) for k,v in state['model'].items() if k.startswith('roberta.')),'Encoder changed')
        need(any(not torch.equal(old[k],v) for k,v in state['model'].items() if k.startswith('classifier.')),'Head unchanged')
    model.load_state_dict(state['model'],strict=True)

@torch.inference_mode()
def extract(model,tok,order,rows,expected,args):
    model.to(args.device).eval()
    need([(x['id'],x['label']) for x in rows]==[(x['id'],x['label']) for x in expected],'Row mismatch')
    chunks=[]; logits=[]
    for start in range(0,len(rows),args.batch):
        batch=r.tokenize(tok,rows[start:start+args.batch],args.max_length,args.device)
        result=model(**batch,output_hidden_states=True)
        chunks.append(torch.stack([x[:,0,:] for x in result.hidden_states[1:]]).float().cpu())
        logits.append(result.logits[:,order].float().cpu())
    z=torch.cat(logits)
    delta=(z-torch.tensor([x['logits'] for x in expected])).abs().max().item()
    need(delta<.005 and z.argmax(1).tolist()==[x['prediction'] for x in expected],
         'Replay mismatch, maximum logit difference '+str(delta))
    print('replay OK',len(rows),'max |delta|',delta,flush=True)
    return torch.cat(chunks,dim=1).to(args.device),delta

def centered(x):
    return x-x.mean(0,keepdim=True)

def gram(x):
    x=centered(x)
    g=x@x.T
    norm=g.norm()
    need(norm.item()>1e-12,'Degenerate or nonfinite representation')
    return g/norm

def alignment(x,y,g,h,perm):
    return dict(cka=(g*h).sum().item(),null_cka=(g*h[perm][:,perm]).sum().item(),
                cosine=F.cosine_similarity(x,y).mean().item(),
                centered_cosine=F.cosine_similarity(centered(x),centered(y)).mean().item())

def means(vals,mask):
    return float(vals[mask].mean()) if mask.any() else None

def errors(ref,other,distances):
    need([x['id'] for x in ref]==[x['id'] for x in other],'Order mismatch')
    r.prediction_report(ref,other)
    labels=np.array([x['label'] for x in ref])
    a,b=[np.array([x['prediction'] for x in rows])==labels for rows in (ref,other)]
    groups=dict(kept=a&b,lost=a&~b,fixed=~a&b,both_wrong=~a&~b)
    z=np.array([x['logits'] for x in ref])
    gold=z[np.arange(len(z)),labels].copy()
    z[np.arange(len(z)),labels]=-np.inf
    margin=gold-z.max(axis=1)
    strata=[]
    for label in range(3):
        idx=np.flatnonzero(a&(labels==label))
        for part in np.array_split(idx[np.argsort(margin[idx],kind='stable')],5):
            if b[part].any() and (~b[part]).any(): strata.append((part[~b[part]],part[b[part]]))
    covered=sum(len(i) for i,j in strata)
    out=dict(n=len(a),accuracy=float(b.mean()),matched_lost=covered,
             **{k:int(v.sum()) for k,v in groups.items()})
    for name,d in distances.items():
        need(np.isfinite(d).all(),'Nonfinite distance')
        out.update({name+'_'+k:means(d,v) for k,v in groups.items()})
        out[name+'_matched_delta']=float(sum(len(i)*(d[i].mean()-d[j].mean()) for i,j in strata)/covered) if covered else None
        out[name+'_auc']=auc((~b[a]).tolist(),d[a].tolist())
    return out

@torch.no_grad()
def analyze(x,y,keep,ref,pred):
    need(len(y)==len(keep) and y.shape[1:]==x.shape[1:],'Invalid layer pairing')
    perm=torch.randperm(x.shape[1],generator=torch.Generator().manual_seed(2026)).to(x.device)
    gx=gram(x[-1]); layers=[]
    for j,k in enumerate(keep):
        h=gram(y[j])
        for kind,i in [('source',k),('output',len(x)-1)]:
            g=gx if i==len(x)-1 else gram(x[i])
            layers.append(dict(student=j+1,base=i+1,pair=kind,**alignment(x[i],y[j],g,h,perm)))
    # PNKA (Kolling et al., Eq. 1), and a leave-self-out sensitivity check.
    pnka=(1-F.cosine_similarity(gx,h)).cpu().numpy()
    gx.fill_diagonal_(0); h.fill_diagonal_(0)
    distances=dict(pnka=pnka,profile=(1-F.cosine_similarity(gx,h)).cpu().numpy(),
        cls=(1-F.cosine_similarity(x[-1],y[-1])).cpu().numpy())
    return dict(layers=layers,errors=errors(ref,pred,distances))

def prerequisites(args):
    src=args.project/'studies'/args.source_study
    path=src/'warmup_full'/'model'
    fit,val=[r.load_rows(src/'data',name) for name in ('fit','selector_val')]
    r.validate_splits(fit,val)
    signature=dict(source=r.model_digest(path),fit=r.rows_digest(fit),selector=r.rows_digest(val),length=args.max_length)
    need(signature==read(OLD/'INPUTS.json')==LOCK['inputs'],'Source or split changed')
    ref=cached('reference')
    need(len(fit)==40000 and len(val)==len(ref)==2000,'Unexpected split sizes')
    missing=[]
    for name,sha in LOCK['contracts'].items():
        folder=OLD/name
        c=read(folder/'contract.json')
        need(digest(c)==sha,'Changed contract '+name)
        for f,expected in c['code'].items():
            file=V2/f if (V2/f).exists() else V2/'baseline'/f
            need(r.file_digest(file)==expected,'Changed v2 code '+str(file))
        if not (folder/'resume.pt').is_file(): missing.append(name)
    need(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    result=dict(missing=missing,available=21-len(missing),fit=len(fit),selector=len(val),
        device=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',torch=str(torch.__version__),
        transformers=r.transformers.__version__,official_test=False)
    print(result,flush=True)
    r.atomic_json(OUT/'inventory.json',result)
    return path,fit,val,ref

def head(args,path,fit,val,ref):
    for seed in args.seeds:
        for name in ('suffix','even'):
            folder=OUT/'head'/f'{name}_head_ce_s{seed}'
            keep=MASKS[name]
            r.train_run(args,path,fit,val,ref,np.ones(len(fit),dtype=np.float32),None,
                        keep,'head','ce',seed,folder)
            model,_,_,_=r.load_model(path,0,'suffix','cpu')
            r.apply_mask(model,keep,'head')
            checkpoint(model,folder,args.budgets[-1],True)
            del model
            scores={}
            for step in [0]+args.budgets:
                pred=r.complete_predictions(folder/f'step_{step}')
                other=cached(f'{name}_full_ce_s{seed}/step_{step}')
                if not step: need([x['prediction'] for x in pred]==[x['prediction'] for x in other],'Initial predictions differ')
                scores[str(step)]=dict(head=errors(ref,pred,{}),full=errors(ref,other,{}))
            r.atomic_json(folder/'verified_head.json',dict(encoder_identical=True,scores=scores))

def representations(args,path,fit,val,ref):
    folder=OUT/'analysis'; folder.mkdir(parents=True,exist_ok=True)
    model,tok,order,_=r.load_model(path,0,'suffix','cpu')
    x,_=extract(model,tok,order,val,ref,args)
    del model
    jobs=[(n+'_cut',n,None,cached(n+'_full_ce_s42/step_0')) for n in ('suffix','even')]
    for seed in args.seeds:
        for name in sorted(LOCK['contracts']):
            if name.endswith('_s'+str(seed)) and (OLD/name/'resume.pt').exists():
                jobs.append((name,name.split('_')[0],OLD/name,cached(name+'/step_1000')))
    cut_features={}
    for name,mask,old,pred in jobs:
        target=folder/(name+'.json')
        if old and target.exists(): continue
        start=time.perf_counter()
        print('Analysis',name,flush=True)
        keep=MASKS[mask]
        model,tok,order,_=r.load_model(path,0,'suffix','cpu')
        r.apply_mask(model,keep,'full')
        if old: checkpoint(model,old,1000)
        y,delta=extract(model,tok,order,val,pred,args)
        result=analyze(x,y,keep,ref,pred)
        if not old:
            cut_features[mask]=y[-1].clone()
        else:
            seed=name.rsplit('_s',1)[1]
            control=cached('full12_full_ce_s'+seed+'/step_1000')
            result['vs_continued']=errors(control,pred,{})
            if mask!='full12':
                initial=cut_features[mask]
                pre=gram(x[-1]); cut=gram(initial)
                # No final features enter the baseline scores below.
                risks={'cut_pnka':(1-F.cosine_similarity(pre,cut)).cpu().numpy(),
                       'cut_cls':(1-F.cosine_similarity(x[-1],initial)).cpu().numpy()}
                for k,rows in [('base',ref),('cut',cached(name+'/step_0')),('early',cached(name+'/step_100'))]:
                    need([v['id'] for v in rows]==[v['id'] for v in ref],'Margin order changed')
                    risks[k+'_risk']=np.array([-margin(v) for v in rows])
                result['early']=errors(ref,pred,risks)
        if mask=='suffix' and old is None:
            need(torch.allclose(x[7],y[-1],atol=1e-5,rtol=1e-5),'Suffix identity audit failed')
        result.update(logit_replay_delta=delta,seconds=time.perf_counter()-start,keep_zero_based=keep)
        r.atomic_json(target,result)
        del model,y
        print(name,result['errors'],flush=True)

def export():
    def table(name,rows):
        if rows:
            with (OUT/name).open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    files=sorted((OUT/'analysis').glob('*.json'))
    table('layers.csv',[dict(run=p.stem,**a) for p in files for a in read(p)['layers']])
    table('errors.csv',[dict(run=p.stem,**read(p)['errors']) for p in files])
    for key in ('early','vs_continued'):
        table(key+'.csv',[dict(run=p.stem,**d[key]) for p in files for d in [read(p)] if key in d])
    table('heads.csv',[dict(run=p.parent.name,step=k,scope=s,**v)
        for p in sorted((OUT/'head').glob('*/verified_head.json')) for k,entry in read(p)['scores'].items() for s,v in entry.items()])
    dst=ROOT/f'REP_SEND_{time.time_ns()}.zip'
    with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv','.jsonl') and 'partial' not in p.name:
                z.write(p,p.relative_to(OUT))
        for p in (ROOT/'run_rep.py',ROOT/'audit_logits.py',ROOT/'v2_lock.json'):z.write(p,p.name)
    print('SEND',dst,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','head','reps','pilot','all','export'])
    parser.add_argument('--seed',type=int,choices=[42,73,101])
    cli=parser.parse_args()
    torch.set_num_threads(4)
    args=r.parse_args(['--project',str(V2.parent),'--stage','head'])
    if cli.stage=='pilot':args.seeds=[42]
    elif cli.seed:args.seeds=[cli.seed]
    with r.study_lock(OUT):
        if cli.stage=='export':export();return
        identity={f:r.file_digest(ROOT/f) for f in ('run_rep.py','audit_logits.py','v2_lock.json')}
        marker=OUT/'protocol.json'
        if marker.exists():need(read(marker)==identity,'Protocol changed, use a fresh output folder')
        r.atomic_json(marker,identity)
        data=prerequisites(args)
        if cli.stage=='check':return
        if cli.stage in ('reps','pilot','all'):representations(args,*data)
        if cli.stage in ('head','pilot','all'):head(args,*data)
        export()

if __name__=='__main__': main()
