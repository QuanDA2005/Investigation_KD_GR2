"""Independent recomputation of the pilot proxy losses from saved scores. No CE training."""
import hashlib,statistics as st,itertools,json
from pathlib import Path
home=Path(__file__).resolve().parent
root=home/'cpu_engineering'
source=home.parents[1]/'encoder/cpu_pilot_data/fit.jsonl'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def key(x):return hashlib.sha256(json.dumps(['exchange6',x['id']],sort_keys=True).encode()).hexdigest()
def group(x):return ' '.join(x['premise'].lower().split())
rows=sorted([json.loads(x) for x in source.read_text(encoding='utf8').splitlines()],key=key)
seen={group(x) for x in rows[:128]}
w=[]
for x in rows[128:]:
    if group(x) in seen:continue
    seen.add(group(x));w.append(x)
    if len(w)==64:break
assert hashlib.sha256(''.join(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n' for x in w).encode()).hexdigest()==read(root/'sample.json')['rank']
def score(m):
    x=read(root/('-'.join(map(str,m))+'.json'))
    assert len(x)==len(w)
    return [sum((value-(i==r['label']))**2 for i,value in enumerate(z)) for z,r in zip(x,w)]
def mask(p):
    a,b=p.split('_')
    return [i for i in range(1,9) if i!=int(b[4:])]+[int(a[3:])]
anchor=st.mean(score(range(1,9)))
locked=read(root/'locked.json')
print('engineering_only',True,'suffix',anchor)
def measure(p):return st.mean(score(mask(p)))
for k,ps in locked.items():
    for p in ps:
        try:print(k,p,measure(p))
        except FileNotFoundError:print(k,p,'pending')
if (root/'summary.json').is_file():
    result=read(root/'summary.json')
    losses={p:measure(p) for p in result['by_pair']}
    assert max(abs(losses[p]-result['by_pair'][p]['actual']) for p in losses)<1e-10
    best=min(losses.values())
    random_gap=st.mean(min(losses[p] for p in group)-best for group in itertools.combinations(losses,3))
    assert abs(random_gap-result['random3_expected_gap'])<1e-10
    for k,ps in locked.items():
        d=result['rules'][k]
        win=min(ps,key=losses.get)
        assert abs(losses[win]-best-d['gap'])<1e-10
        assert (win if losses[win]<anchor else 'suffix')==d['selected']
    print('PASS actual 32, gap, all 4960 triples, decision')

