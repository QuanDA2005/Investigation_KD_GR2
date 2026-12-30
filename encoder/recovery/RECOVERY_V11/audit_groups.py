"""Post-hoc audit on V10B only. Run from this project. No fitting or GPU."""
from pathlib import Path
from collections import Counter
import json,sys,hashlib
here=Path(__file__).resolve().parent
lab=here.parent/'LABELED_V10'
sys.path.insert(0,str(lab/'RESEARCH_AFTER_V10'))
import audit_v10b as a
z=lab/'V10B_RESULTS_1798640040864670100/V10B_SEND_all_1798640040864670100.zip'
a.need(hashlib.sha256(z.read_bytes()).hexdigest()=='b91c39e9daa5624dcdb7a99c3276c9511ee803d5d57df35c6952ed016f72ee5d','V10B hash')
t,ids,_=a.load(z)
out={};sums=Counter();multi=Counter()
for seed in a.SEEDS:
    c=Counter()
    for i in ids:
        y=t['F'][i]['label']
        old=t[f'6_kd_s{seed}'][i]
        f=t['F'][i]['native']==y
        e=t[f'8_kd_s{seed}'][i]['native']==y
        k=old['native']==y
        group='K' if k else ('R' if e and f else 'other')
        c[group]+=1
        c['correct_F8S_'+str(int(f))+str(int(e))+str(int(k))]+=1
        for h in ['u_only_N','u']:
            c[group+'_'+h+'_flips']+=int((old[h]==y)!=k)
        if group=='R':
            multi[i]+=1
            c['R_'+'CEN'[y]+'as'+'CEN'[old['native']]]+=1
    a.need(sum(c[x] for x in ['K','R','other'])==3000,'partition')
    out[seed]=dict(sorted(c.items()));sums.update(c)
a.need((sums['K'],sums['K_u_only_N_flips'],sums['R_u_only_N_flips']+sums['other_u_only_N_flips'])==(6798,501,345),'replay')
out['total']=dict(sorted(sums.items()))
out['R_seed_count']=dict(Counter(multi[i] for i in ids))
print(json.dumps(out['total']),out['R_seed_count'])
(here/'groups_V10B.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
