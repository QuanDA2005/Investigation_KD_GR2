"""CE early warning vs observed end-of-training difference. Imports the checked ranking helpers."""
from screen import F,idx,seeds,archive,rank,save,ok,zipfile,st,collections
from audit_logits import read
def get(key,t,s):
    x=read(z,f'{key}_s{s}/step_{t}')
    if [(i['id'],i['label'],i['premise_group']) for i in x]!=[(i['id'],i['label'],i['premise_group']) for i in F]:raise ValueError('mismatch')
    return x
rows=[]
with zipfile.ZipFile(archive) as z:
    for s in seeds:
        e=get('suffix_full_ce',100,s); c=get('full12_full_ce',100,s)
        re,rc,rf=rank(e),rank(c),rank(F)
        subsets={'all_F_correct':idx,'missed_early':[i for i in idx if not ok(e[i])],
                 'missed_only_by_student':[i for i in idx if ok(c[i]) and not ok(e[i])]}
        for k in [50,100,200]:
            for name,key in [('weak_student',lambda i:re[i]),('weak_F',lambda i:rf[i]),
                             ('rank_drop',lambda i:re[i]-rc[i]),('stable_then_weak',lambda i:(not ok(c[i]),re[i]))]:
                subsets[f'{name}_{k}']=sorted(idx,key=lambda i:(key(i),F[i]['id']))[:k]
        for r in seeds:
            if r==s:continue
            ce=get('suffix_full_ce',1000,r)
            for o in ['kd','gated_kd']:
                other=get(f'suffix_full_{o}',1000,r)
                for name,I in subsets.items():
                    saved=sum(not ok(ce[i]) and ok(other[i]) for i in I)
                    broken=sum(ok(ce[i]) and not ok(other[i]) for i in I)
                    rows.append(dict(obj=o,subset=name,scorer=s,outcome=r,n=len(I),
                         ce_wrong=sum(not ok(ce[i]) for i in I),saved=saved,broken=broken,net=saved-broken))
save('benefit.csv',rows)
summary=[]
for o in ['kd','gated_kd']:
    for name in subsets:
        v=[x for x in rows if x['obj']==o and x['subset']==name]
        out=dict(obj=o,subset=name,**{k:st.mean(row[k] for row in v) for k in ['n','ce_wrong','saved','broken','net']},
                 min_net=min(x['net'] for x in v),max_net=max(x['net'] for x in v))
        summary.append(out)
        print(' '.join(str(round(x,2)) if isinstance(x,float) else str(x) for x in out.values()))
save('benefit_mean.csv',summary)
