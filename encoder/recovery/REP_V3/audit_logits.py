"""Read-only analysis of the three-seed export. Python stdlib only."""
from pathlib import Path
import json,zipfile,hashlib,sys,csv,statistics
root=Path(__file__).resolve().parent
lock=json.loads((root/'v2_lock.json').read_text())
def read(z,key):
    data=z.read(key+'/predictions.jsonl')
    if hashlib.sha256(data).hexdigest()!=lock['predictions'][key+'/metrics.json']:raise ValueError(key)
    return [json.loads(line) for line in data.splitlines()]
def margin(x):
    y=x['label']
    return x['logits'][y]-max(t for j,t in enumerate(x['logits']) if j!=y)
def ok(x):return x['prediction']==x['label']
def auc(flags,scores):
    a=sorted(zip(scores,flags))
    pos=sum(flags);neg=len(a)-pos
    if not pos*neg:return None
    wins=0;start=0;below=0
    while start<len(a):
        stop=start+1
        while stop<len(a) and a[stop][0]==a[start][0]:stop+=1
        yes=sum(y for _,y in a[start:stop]);no=stop-start-yes
        wins+=yes*(below+no/2);below+=no;start=stop
    return wins/(pos*neg)
def main(path):
    rows=[]
    with zipfile.ZipFile(path) as z:
        base=read(z,'reference')
        ids=[(x['id'],x['label'],x['premise_group']) for x in base]
        assert len(ids)==2000 and len(set(ids))==2000
        idx=[j for j,x in enumerate(base) if ok(x)]
        for name in sorted(lock['contracts']):
            a,b,c=[read(z,name+'/step_'+str(step)) for step in (0,100,1000)]
            for subset in (a,b,c):
                assert [(x['id'],x['label'],x['premise_group']) for x in subset]==ids
            lost=[not ok(c[i]) for i in idx]
            d=dict(run=name,eligible=len(idx),lost=sum(lost),fixed=sum(ok(y) and not ok(x) for x,y in zip(base,c)),
                correct_final=sum(map(ok,c)),wrong_at100=sum(not ok(b[i]) for i in idx),
                lost_correct_at100=sum(ok(b[i]) and not ok(c[i]) for i in idx))
            for k,v in [('base',base),('cut',a),('100',b)]:
                d['auc_'+k]=auc(lost,[-margin(v[i]) for i in idx])
            rows.append(d)
    with (root/'logit_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for prefix in sorted(set(x['run'].rsplit('_s',1)[0] for x in rows)):
        subset=[x for x in rows if x['run'].rsplit('_s',1)[0]==prefix]
        print(prefix,' '.join(f'{k}={statistics.mean(x[k] for x in subset):.4f}' for k in list(rows[0])[2:]))
if __name__=='__main__':main(Path(sys.argv[1]))
