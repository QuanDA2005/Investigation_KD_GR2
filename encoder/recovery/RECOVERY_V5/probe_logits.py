"""Post-hoc diagnostics. Five-fold group splits on old selector only. Not the V5 frozen-feature probe."""
from pathlib import Path
import sys,zipfile,statistics as st,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'REP_V3'))
from audit_logits import read
def solve(a,b):
    t=[x[:]+y[:] for x,y in zip(a,b)]
    for k in range(3):
        j=max(range(k,3),key=lambda i:abs(t[i][k]))
        t[k],t[j]=t[j],t[k]
        r=t[k][k]
        if abs(r)<1e-12:raise ValueError('singular')
        t[k]=[x/r for x in t[k]]
        for j in range(3):
            if j!=k:t[j]=[a-t[j][k]*v for a,v in zip(t[j],t[k])]
    return [x[3:] for x in t]
def diagnostic(rows):
    a=range(3)
    folds=[int(x['premise_group'][:8],16)//10%5 for x in rows]
    # Premise hashes of selector rows end in decimal digit 8. Do not take modulo 5 directly.
    out={}
    for f in range(5):
        train=[x for i,x in enumerate(rows) if folds[i]!=f]
        val=[x for i,x in enumerate(rows) if folds[i]==f]
        assert train and val and not ({x['premise_group'] for x in train}&{x['premise_group'] for x in val})
        mu=[st.mean(x['logits'][j] for x in train) for j in a]
        prior=[st.mean(x['label']==j for x in train) for j in a]
        x0=lambda x:[x['logits'][i]-mu[i] for i in a]
        X=list(map(x0,train))
        gram=[[sum(x[i]*x[j] for x in X) for j in a] for i in a]
        reg=.1*sum(gram[i][i] for i in a)/3
        A=[[gram[i][j]+(i==j)*reg for j in a] for i in a]
        B=[[sum(x[i]*((v['label']==j)-prior[j]) for x,v in zip(X,train)) for j in a] for i in a]
        W=solve(A,B)
        assert max(abs(sum(A[i][k]*W[k][j] for k in a)-B[i][j]) for i in a for j in a)<1e-6
        for r in val:
            x=x0(r)
            pred=[prior[j]+sum(x[i]*W[i][j] for i in a) for j in a]
            out[r['id']]=[int(max(a,key=z.__getitem__)==r['label']) for z in [r['logits'],x,pred]]
    assert len(out)==len(rows)==2000
    return dict(zip(['as_is','mean_center','ridge_logits'],[sum(x)/len(x)*100 for x in zip(*out.values())]))
def main():
    data={}
    with zipfile.ZipFile(next(root.parent.glob('evidence/KD_*/GR2_KD_SEND_3seeds_*.zip'))) as z:
        for folder in ['reference','suffix_full_ce_s42/step_0','even_full_ce_s42/step_0']:
            data[folder]=diagnostic(read(z,folder))
    print(data)
    p=root/'probe_logits.json'
    if not p.exists():p.write_text(json.dumps(data,indent=2))
    else:assert data==json.loads(p.read_text())
if __name__=='__main__':main()

