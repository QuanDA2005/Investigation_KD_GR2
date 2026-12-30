"""Audit completed v2 results only. Run with Python -B in DIRECTION_V7. No new training."""
from pathlib import Path
import json,sys,zipfile,collections,statistics as st
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'REP_V3'))
from audit_logits import read,ok
path=next(here.parent.glob('evidence/KD_*/GR2_KD_SEND_3seeds*.zip'))
seeds=[42,73,101]
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None
    F=read(z,'reference')
    assert len(F)==2000
    def load(m,o,z=z):
        a=[read(z,f'{m}_full_{o}_s{s}/step_1000') for s in seeds]
        tags=lambda v:[(r['id'],r['label'],r['premise_group']) for r in v]
        assert all(tags(x)==tags(F) for x in a)
        return a
    full=load('full12','ce')
    voted=lambda runs,i:sum(ok(r[i]) for r in runs)
    always={i for i,f in enumerate(F) if ok(f) and voted(full,i)==3}
    base_ok={i for i,f in enumerate(F) if ok(f)}
    results=dict(archive=path.name,split='internal selector only',n=len(F),F=len(base_ok),stable=len(always),seed_order=seeds)
    for m in ['suffix','even']:
        ce=load(m,'ce')
        persistent={i for i in always if voted(ce,i)==0}
        out={}
        for o in ['ce','kd','gated_kd']:
            a=ce if o=='ce' else load(m,o)
            err=lambda v:{i for i in always if not ok(v[i])}
            stable_err=list(map(err,a))
            stats=[]
            for j,x in enumerate(a):
                u={i for i,r in enumerate(x) if ok(r)}
                v={i for i,r in enumerate(full[j]) if ok(r)}
                loss=v-u;gain=u-v
                assert len(u)==len(v)-len(loss)+len(gain)
                stats.append(dict(n_correct=len(u),full_matched_loss=len(loss),full_matched_gain=len(gain),
                   F_loss=len(base_ok-u),F_gain=len(u-base_ok),stable_loss=len(err(x)),persistent_ce_repaired=len(persistent&u),
                   stable_ce_repaired=len(err(ce[j])-err(x)),stable_ce_harmed=len(err(x)-err(ce[j]))))
            out[o]=dict(rows=stats,stable_lost_any=len(set.union(*stable_err)),stable_lost_all=len(set.intersection(*stable_err)),
                persistent_ce_repaired_all=sum(voted(a,i)==3 for i in persistent),
                persistent_ce_repaired_any=sum(voted(a,i)>0 for i in persistent),
                averages={k:st.mean(x[k] for x in stats) for k in stats[0]})
        results[m]=out
    print({k:v for k,v in results.items() if k not in ['suffix','even']})
    for m in ['suffix','even']:
        for o,d in results[m].items():
            print(m,o,{k:v for k,v in d.items() if k not in ['rows','averages']},[round(x,2) for x in d['averages'].values()])
p=here/'audit_errors.json'
if p.exists():assert json.loads(p.read_text())==results
else:p.write_text(json.dumps(results,indent=2))

