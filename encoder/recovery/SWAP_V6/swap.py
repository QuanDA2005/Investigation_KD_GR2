"""One exchange around a fixed suffix cut. Offline. Does not access dev, reserve or official test."""
import sys,time,hashlib,json,itertools,argparse,zipfile
from pathlib import Path
H=Path(__file__).resolve().parent
V=H.parent
sys.path.insert(0,str(V/'REP_V3'))
import run_rep as v
from run_rep import r,torch,np,need,read
base=tuple(range(8))
def plus(i):return base+(i,)
def minus(j):return tuple(a for a in base if a!=j)
def both(i,j):return minus(j)+(i,)
pairs=list(itertools.product(range(8,12),base))
def keys():return [base]+[plus(i) for i in range(8,12)]+[minus(j) for j in base]
def pick(rows,a,b):
    order=sorted(rows,key=lambda x:v.digest(['exchange6',x['id']]))
    u=order[:a]
    group=lambda x:' '.join(x['premise'].lower().split())
    old=set(map(group,u))
    w=[]
    for x in order[a:]:
        if group(x) not in old:
            old.add(group(x));w.append(x)
            if len(w)==b:break
    need(len(w)==b,'too few pairs')
    r.validate_splits(u,w)
    return u,w
def ridge(x,y,test):
    x=x.astype(float);mu=x.mean(0);x-=mu
    t=np.eye(3)[y];m=t.mean(0);lam=max(1e-9,.1*(x*x).sum()/x.shape[1])
    if len(x)<x.shape[1]:w=x.T@np.linalg.solve(x@x.T+lam*np.eye(len(x)),t-m)
    else:w=np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@(t-m))
    return (test-mu)@w+m
def loss(z,y):return float(((z-y)**2).sum(1).mean())
def choices(values):return sorted(pairs,key=lambda p:(values[p],p))
def score(z,y):
    # Single perturbations only. No access to any exchange measurement.
    b=z[base];L=loss(b,y)
    independent={};joint={};raw={}
    for ij in pairs:
        i,j=ij
        a=z[plus(i)];d=z[minus(j)]
        independent[ij]=loss(a,y)+loss(d,y)-L
        joint[ij]=loss(a+d-b,y)
        raw[ij]=float(2*((a-b)*(d-b)).sum(1).mean())
        need(abs(joint[ij]-independent[ij]-raw[ij])<1e-7,'interaction identity')
    return independent,joint,raw
def show(k):return '-'.join(str(a+1) for a in k)
def name(p):return f'add{p[0]+1}_drop{p[1]+1}'
def screen(modelpath,fit,args,root,a,b):
    u,w=pick(fit,a,b); y=np.eye(3)[[x['label'] for x in w]]
    r.atomic_json(root/'sample.json',dict(fit=r.rows_digest(u),rank=r.rows_digest(w),sizes=[a,b]))
    model,tok,_,_=r.load_model(modelpath,0,'suffix',args.device)
    model.eval();layers=list(model.roberta.encoder.layer)
    need(len(layers)==12,'wrong model')
    @torch.no_grad()
    def feat(k):
        model.roberta.encoder.layer=torch.nn.ModuleList([layers[i] for i in k])
        model.config.num_hidden_layers=len(k)
        data=u+w;parts=[]
        for t in range(0,len(data),args.batch):
            x=r.tokenize(tok,data[t:t+args.batch],args.max_length,args.device)
            parts.append(model.roberta(**x).last_hidden_state[:,0].float().cpu().numpy())
        X=np.concatenate(parts)
        return ridge(X[:a],[x['label'] for x in u],X[a:])
    z={}
    start=time.perf_counter()
    for k in keys()+[both(*p) for p in pairs]:
        path=root/(show(k)+'.json')
        if path.exists():q=np.array(read(path))
        else:
            q=feat(k)
            need(q.shape==(b,3) and np.isfinite(q).all(),'invalid features')
            r.atomic_json(path,q.tolist())
        z[k]=q
        print('probe',len(z),show(k),round(loss(q,y),5),round(time.perf_counter()-start,1),flush=True)
        if len(z)==13:
            independent,joint,cross=score(z,y)
            short={n:[name(p) for p in choices(d)[:3]] for n,d in [('independent',independent),('matched',joint)]}
            file=root/'locked.json'
            if file.exists():need(short==read(file),'screen changed')
            else:r.atomic_json(file,short)
            print('Shortlists',short,flush=True)
    return summarize(z,y,short,independent,joint,cross)
def summarize(z,y,short,independent,joint,cross):
    actual={p:loss(z[both(*p)],y) for p in pairs}
    best=min(actual.values())
    measured=choices(actual)
    anchor=loss(z[base],y)
    out=dict(anchor=anchor,oracle=best,oracle_pair=name(measured[0]),by_pair={},rules={})
    for p in pairs:
        out['by_pair'][name(p)]=dict(independent=independent[p],matched=joint[p],cross=cross[p],actual=actual[p])
    for method,values in [('independent',independent),('matched',joint)]:
        order=choices(values)
        assert [name(p) for p in order[:3]]==short[method]
        win=min(order[:3],key=lambda p:(actual[p],p))
        out['rules'][method]=dict(first=name(order[0]),first_rank=1+measured.index(order[0]),top3=short[method],best_checked=name(win),
            selected=name(win) if actual[win]<anchor else 'suffix',probe_loss=actual[win],gap=actual[win]-best,
            mae=float(np.mean([abs(values[p]-actual[p]) for p in pairs])),
            pair_accuracy=sum(actual[p]<actual[q] for p,q in itertools.combinations(order,2))/496)
    out['random3_expected_gap']=float(np.mean([min(actual[p] for p in subset)-best for subset in itertools.combinations(pairs,3)]))
    return out
def main():
    mode=argparse.ArgumentParser()
    mode.add_argument('stage',choices=['cpu','check','screen'])
    stage=mode.parse_args().stage
    cpu=stage=='cpu'
    root=H/('cpu_engineering' if cpu else 'pc_fit')
    torch.set_num_threads(4)
    with r.study_lock(root):
        args=r.parse_args(['--project',str(V.parent),'--device','cpu' if cpu else 'cuda'])
        if cpu:
            b=V.parent/'encoder'
            src=b/'models/nli-roberta-base';fit=r.load_rows(b/'cpu_pilot_data','fit')
            args.batch=8;args.max_length=96
        else:
            v.OUT=root
            src,fit,_,_=v.prerequisites(args)
        cfg=dict(source=r.model_digest(src),fit=r.rows_digest(fit),code=r.file_digest(Path(__file__)),device=args.device,length=args.max_length,
                 batch=args.batch,torch=str(torch.__version__),transformers=r.transformers.__version__,engineering_only=cpu)
        file=root/'binding.json'
        if file.exists():need(cfg==read(file),'source or implementation changed')
        else:r.atomic_json(file,cfg)
        if stage=='check':print('CHECK OK');return
        info=screen(src,fit,args,root,*((128,64) if cpu else (1024,1024)))
        info['engineering_only']=cpu
        r.atomic_json(root/'summary.json',info)
        print({k:x for k,x in info.items() if k!='by_pair'},flush=True)
        with zipfile.ZipFile(H/f'SWAP_{stage}_{time.time_ns()}.zip','x',zipfile.ZIP_DEFLATED) as z:
            for f in ('summary.json','locked.json','binding.json','sample.json'):z.write(root/f,f)
            z.write(H/'swap.py','swap.py')
if __name__=='__main__':main()
