"""Descriptive diagnostics of the predeclared perturbation model. Input summary.json or audit.json."""
from pathlib import Path
import sys,json,statistics as st,math,itertools
def check(d):
    rows=list(d['by_pair'].values())
    assert len(rows)==32
    actual=[x['actual'] for x in rows];baseline=[x['independent'] for x in rows];joint=[x['matched'] for x in rows]
    real=[a-b for a,b in zip(actual,baseline)]
    cross=[x['cross'] for x in rows]
    assert max(abs(x+y-z) for x,y,z in zip(cross,baseline,joint))<1e-6
    benefit=[abs(a-b)-abs(a-c) for a,b,c in zip(actual,baseline,joint)]
    comp={}
    for i,j in itertools.combinations(range(len(rows)),2):
        truth=actual[i]-actual[j]
        if truth==0:continue
        def direction(arr):
            diff=truth*(arr[i]-arr[j])
            return 'tie' if diff==0 else ('hit' if diff>0 else 'miss')
        key=direction(baseline)+'_to_'+direction(joint)
        comp[key]=comp.get(key,0)+1
    denom=2*sum(x*x for x in cross)
    return dict(pairs=32,cross_correct_sign=sum(x*y>0 for x,y in zip(cross,real)),cross_reduces_absolute_error=sum(v>0 for v in benefit),
        mean_abs_true_residual=st.mean(map(abs,real)),mean_abs_predicted_correction=st.mean(map(abs,cross)),
        mean_absolute_error_reduction=st.mean(benefit),rank_changes=comp,
        mse_gain=st.mean([2*x*y-x*x for x,y in zip(cross,real)]))
if __name__=='__main__':
    raw=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    if 'by_pair' in raw:out=check(raw)
    else:out={k:check(raw[k]) for k in ['old','repaired']}
    print(json.dumps(out,indent=2))
