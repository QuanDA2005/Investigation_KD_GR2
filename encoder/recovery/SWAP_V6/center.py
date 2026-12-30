"""Retrospective diagnostic. Do not treat as prespecified V6. Reads summary.json or pc6/audit.json."""
import sys,json,itertools,statistics as st,math
from pathlib import Path
names=[f'add{i}_drop{j}' for i in range(9,13) for j in range(1,9)]
def centered(z):
    out={}
    for k in names:
        a,b=k.split('_')
        out[k]=z[k]-st.mean(z[j] for j in names if j.split('_')[0]==a)-st.mean(z[j] for j in names if j.split('_')[1]==b)+st.mean(z.values())
    return out
def sq(x):return sum(v**2 for v in x.values())
def ratio(x,y):return x/y if y else None
def measure(result):
    v=result['by_pair']
    delta={k:v[k]['cross'] for k in names}
    i={k:v[k]['independent'] for k in names}
    t={k:v[k]['actual'] for k in names}
    d=centered(delta);r=centered(t)
    assert all(abs(x)<1e-6 for x in centered(i).values())
    for a in range(9,13):assert abs(sum(d[k] for k in names if k.startswith('add'+str(a)+'_')))<1e-7
    q={k:i[k]+d[k] for k in names}
    order=sorted(names,key=q.get)
    return dict(n_positive=sum(x>0 for x in delta.values()),n_independent_negative=sum(x<0 for x in i.values()),
        pair_share_of_correction_variation=ratio(sq(d),sq({k:x-st.mean(delta.values()) for k,x in delta.items()})),
        cosine_pair_effect=ratio(sum(r[k]*d[k] for k in names),math.sqrt(sq(r)*sq(d))),
        true_pair_fraction_variation=ratio(sq(r),sq({k:x-st.mean(t.values()) for k,x in t.items()})),
        centered_top3=order[:3],centered_gap=min(t[k] for k in order[:3])-min(t.values()),
        centered_pair_acc=sum(t[a]<t[b] for a,b in itertools.combinations(order,2))/496)
if __name__=='__main__':
    v=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    print(json.dumps(measure(v) if 'by_pair' in v else {k:measure(v[k]) for k in ('old','repaired')},indent=2))

