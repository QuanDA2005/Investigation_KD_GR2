"""GR2 exploratory evaluation. No student fitting, no test split. Uses v2 + REP_V3."""
import hashlib,sys,math,csv,zipfile,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def masks(keep):
    removed=sorted(set(range(12))-set(keep))
    if len(removed)!=4 or len(keep)!=8:raise ValueError('12 -> 8 protocol')
    return removed,[tuple(sorted(keep+[k for j,k in enumerate(removed) if i>>j&1])) for i in range(16)]
def effects(m):
    # m[S,i] = gold margin after restoring exactly S to the pruned encoder.
    if m.shape[0]!=16 or not np.isfinite(m).all():raise ValueError('Need 16 finite margins')
    phi=[];pairs=[]
    for i in range(4):
        u=1<<i
        phi.append(sum((m[s|u]-m[s])/(4*math.comb(3,s.bit_count())) for s in range(16) if not s&u))
        for j in range(i+1,4):
            v=1<<j
            pairs.append(np.mean([m[s|u|v]-m[s|u]-m[s|v]+m[s] for s in range(16) if not s&(u|v)],axis=0))
    if not np.allclose(np.sum(phi,axis=0),m[-1]-m[0],atol=1e-7):raise ValueError('Efficiency identity')
    return np.array(phi),np.array(pairs)
def folds(rows):
    return np.array([int(hashlib.sha256(('gr2:'+x['premise_group']).encode()).hexdigest(),16)%5 for x in rows])
def crossfit(features,target,groups):
    # Fixed ridge. Held-out folds are disjoint by premise, not an independent benchmark.
    pred=np.full(len(groups),np.nan)
    for k in range(5):
        test=groups==k
        if not test.any():continue
        train=~test
        if not train.any():raise ValueError('Too few groups')
        x=features[train];y=target[train]
        sd=x.std(axis=0);sd[sd<1e-7]=1
        z=(x-x.mean(axis=0))/sd
        beta=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y-y.mean()))
        pred[test]=(features[test]-x.mean(axis=0))/sd@beta+y.mean()
    if not np.isfinite(pred).all():raise ValueError('Nonfinite OOF')
    return pred
def table(p,arr):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
def assess(mask,ref,initial,m,phi,pairs,pnka,loader,auc):
    ids=[x['id'] for x in ref];labs=np.array([x['label'] for x in ref])
    def labels(pred):
        if [x['id'] for x in pred]!=ids or [x['label'] for x in pred]!=labs.tolist():raise ValueError('Row mismatch')
        return np.array([x['prediction'] for x in pred])==labs
    good=labels(ref);fold=folds(ref)
    x=np.column_stack([np.eye(3)[labs],np.log1p([x['tokens'] for x in ref]),m[-1],m[0],labels(initial)])
    features={'margin':x,'margin_pnka':np.column_stack([x,pnka]),
              'margin_restoration':np.column_stack([x,phi.T,pairs.T]),
              'all':np.column_stack([x,pnka,phi.T,pairs.T])}
    rows=[]
    for seed in (42,73,101):
        full=labels(loader('full12','ce',seed))
        ce=labels(loader(mask,'ce',seed))
        for obj in ('kd','gated_kd'):
            kd=labels(loader(mask,obj,seed))
            utility=kd.astype(float)-ce
            ix=good & full
            if ix.sum()<10:raise ValueError('Too few reference correct rows')
            for name,xx in features.items():
                risk=crossfit(xx[ix],(~ce[ix]).astype(float),fold[ix])
                benefit=crossfit(xx,utility,fold)
                chosen=np.argsort(-benefit,kind='stable')[:len(utility)//5]
                rows.append(dict(mask=mask,seed=seed,kd=obj,features=name,eligible=int(ix.sum()),ce_losses=int((~ce[ix]).sum()),
                    loss_auc=auc((~ce[ix]).tolist(),risk.tolist()),benefit_mse=float(np.mean((utility-benefit)**2)),
                    constant_mse=float(np.mean((utility-crossfit(np.zeros((len(ce),1)),utility,fold))**2)),
                    top_n=len(chosen),wins=int(sum(utility[chosen]>0)),harms=int(sum(utility[chosen]<0)),
                    top_net_pp=float(utility[chosen].mean()*100),overall_pp=float(utility.mean()*100)))
    return rows
def main():
    sys.path.insert(0,str(HERE.parent/'REP_V3'))
    import run_rep as v
    import torch
    r=v.r
    args=r.parse_args(['--project',str(HERE.parent.parent),'--stage','head'])
    out=HERE/'results';out.mkdir(exist_ok=True)
    v.OUT=out
    with r.study_lock(out):
        path,_,val,ref=v.prerequisites(args)
        model,tok,order,_=r.load_model(path,0,'suffix','cuda')
        model.eval()
        original=list(model.roberta.encoder.layer)
        plans={k:masks(v.MASKS[k]) for k in ['suffix','even']}
        union={s for _,plan in plans.values() for s in plan}
        assert len(union)==30
        store={};hidden={};replays={}
        y=np.array([x['label'] for x in val])
        if [(x['id'],x['label']) for x in val]!=[(x['id'],x['label']) for x in ref]:raise ValueError('Val order')
        def loader(name,obj,seed,step=1000):return v.cached(f'{name}_full_{obj}_s{seed}/step_{step}')
        init={n:loader(n,'ce',42,0) for n in plans}
        with torch.inference_mode():
            for index,keep in enumerate(sorted(union,key=lambda s:(-len(s),s)),1):
                model.roberta.encoder.layer=torch.nn.ModuleList([original[j] for j in keep])
                model.config.num_hidden_layers=len(keep);model.eval()
                print(index,'/ 30',keep,flush=True)
                endpoint=len(keep) in (8,12);z=[];h=[]
                for j in range(0,len(val),args.batch):
                    batch=r.tokenize(tok,val[j:j+args.batch],args.max_length,args.device)
                    res=model(**batch,output_hidden_states=endpoint)
                    z.append(res.logits[:,order].float().cpu().numpy())
                    if endpoint:h.append(res.hidden_states[-1][:,0,:].float())
                z=np.concatenate(z).astype('float64')
                if endpoint:
                    target=ref if len(keep)==12 else init[next(n for n,(_,plan) in plans.items() if plan[0]==keep)]
                    if [x['id'] for x in target]!=[x['id'] for x in ref]:raise ValueError('Initial order')
                    diff=float(abs(z-np.array([x['logits'] for x in target])).max())
                    if not diff<.005 or list(z.argmax(1))!=[x['prediction'] for x in target]:raise ValueError('Replay failed')
                    replays[str(keep)]=diff;hidden[keep]=v.gram(torch.cat(h))
                gold=z[np.arange(len(y)),y].copy()
                z[np.arange(len(y)),y]=-np.inf
                store[keep]=gold-z.max(axis=1)
            score=[];layers=[]
            for name,(removed,plan) in plans.items():
                m=np.stack([store[s] for s in plan])
                phi,pairs=effects(m)
                pnka=(1-torch.nn.functional.cosine_similarity(hidden[plan[-1]],hidden[plan[0]])).cpu().numpy()
                score.extend(assess(name,ref,init[name],m,phi,pairs,pnka,loader,v.auc))
                import itertools
                for kind,variables,values in [('shapley',[(i,) for i in removed],phi),('pair',list(itertools.combinations(removed,2)),pairs)]:
                    for indexes,value in zip(variables,values):
                        layers.append(dict(mask=name,measure=kind,blocks_one_based='_'.join(str(k+1) for k in indexes),
                          mean=float(value.mean()),mean_abs=float(abs(value).mean()),fraction_positive=float((value>0).mean())))
        table(out/'effects.csv',layers);table(out/'scores.csv',score)
        r.atomic_json(out/'audit.json',dict(replay=replays,split='selector_val exploratory',inputs=v.LOCK['inputs'],unique_masks=len(union),version='v4.0'))
        dest=HERE/f'BLOCK_SEND_{time.time_ns()}.zip'
        with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as archive:
            for f in [out/'effects.csv',out/'scores.csv',out/'inventory.json',out/'audit.json',Path(__file__)]:archive.write(f,f.name)
        print('SEND',dest)
if __name__=='__main__':main()
