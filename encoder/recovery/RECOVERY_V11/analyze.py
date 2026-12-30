"""Paired summaries with one shared bootstrap over premises. Works without torch."""
import csv,io,zipfile,json,sys,random,math,hashlib
from collections import Counter
from pathlib import Path
from design import ARMS,SEEDS,contrast_rows,require,STEPS
def interval(vals,nseeds,B=5000):
    # Counts of tied per-ID differences suffice for exact sampling with replacement.
    hist=Counter(vals);options=list(hist)
    rand=random.Random(20261230)
    scale=100/(nseeds*len(vals))
    dist=sorted(sum(rand.choices(options,weights=list(hist.values()),k=len(vals)))*scale for _ in range(B))
    return [round(x,4) for x in (sum(vals)*scale,dist[B//40],dist[B-1-B//40])]
def analyze(path):
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'ZIP')
        def read(k):return json.loads(z.read(k))
        def data(k):return list(csv.DictReader(io.StringIO(z.read(k).decode())))
        meta=read('manifest.json');seeds=meta['seeds']
        require(seeds==list(SEEDS[:len(seeds)]) and seeds and meta['official_test'] is False,'plan')
        for k,h in meta['code'].items():require(hashlib.sha256(z.read('code/'+k)).hexdigest()==h,'code '+k)
        require(meta['slice_sha']==read('code/inputs.json')['slice_sha'],'slice')
        rows=data('rows.csv');y=[int(r['label']) for r in rows]
        require(len(rows)==len(set(r['id'] for r in rows))==3000 and set(y)=={0,1,2},'ids')
        summary=data('summary.csv');metrics={(int(r['seed']),r['arm'],int(r['step'])):r for r in summary}
        require(len(metrics)==len(summary)==len(seeds)*(4+4*len(ARMS)),'summary')
        vals={}
        for s in seeds:
            group=read(f'groups_{s}.json')
            require(0<group['rescue']<=40000-group['protect'],'fit counts')
            trace=None
            for arm in ARMS:
                records=read(f'{arm}_{s}/history.json')
                require([x['step'] for x in records]==list(range(1001,2001)) and all(math.isfinite(x['loss']) for x in records),'invalid log')
                sig=[x['draw_sha'] for x in records]
                require(trace is None or sig==trace,'draw mismatch')
                trace=sig
            table=data(f'pred_{s}.csv')
            require(len(table)==len(y),'length')
            cols={k:[int(t[k]) for t in table] for k in table[0]}
            require(all(set(a)<={0,1,2} for a in cols.values()),'prediction')
            vals[s]=cols
            for (seed,name,step),row in metrics.items():
                if seed!=s:continue
                k=name if step in (0,1000,2000) else name+'_'+str(step)
                pred=cols[k];a=cols['start6'];f=cols['F'];e=cols['start8']
                n=sum(x==lab for x,lab in zip(pred,y))
                require(abs(float(row['accuracy'])-n/30)<1e-6,'accuracy')
                for field,ct in [('fixed',sum(u!=l==b for u,l,b in zip(a,y,pred))),
                    ('broken',sum(u==l!=b for u,l,b in zip(a,y,pred))),
                    ('lost_F',sum(u==l!=b for u,l,b in zip(f,y,pred))),
                    ('R_saved',sum(v==w==l==b and u!=l for v,w,l,b,u in zip(f,e,y,pred,a)))]:
                    require(int(row[field])==ct,field)
    print('Verified matched draws and per-ID scores. ACC pp vs control, seed deltas, fixed, broken.',flush=True)
    out=[]
    for left,right in contrast_rows():
        events=[[int(a==l)-int(b==l) for a,b,l in zip(vals[s][left],vals[s][right],y)] for s in seeds]
        ds=[round(sum(x)/30,4) for x in events]
        sums=[sum(x) for x in zip(*events)]
        # Paired CIs for final three seeds only. Pilot outcomes remain descriptive.
        ci=interval(sums,len(seeds)) if len(seeds)==3 else [round(sum(sums)/(30*len(seeds)),4),None,None]
        gain=sum(x.count(1) for x in events);harm=sum(x.count(-1) for x in events)
        row=dict(method=left,control=right,mean_pp=ci[0],lower=ci[1],upper=ci[2],seed_pp=ds,fixed=gain,broken=harm)
        if (left,right)==('repair_guard','kd_more'):
            for label,field in [('lost_F','F'),('broken_vs_initial6','start6')]:
                deltas=[sum(-events[j][i] for j,s in enumerate(seeds) if vals[s][field][i]==y[i]) for i in range(len(y))]
                row[label]=interval(deltas,len(seeds)) if len(seeds)==3 else [round(sum(deltas)/30,4),None,None]
                print('Harm change in pp per all examples',label,row[label])
        out.append(row);print(left,right,ci,ds,gain,harm,flush=True)
    return out
if __name__=='__main__':analyze(Path(sys.argv[1]))
