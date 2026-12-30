from selector import *
from pair_core import *
xs=source();pairs=match(xs)
assert len(set(i for x in pairs for i in x[:2]))==2*len(pairs)
out=[]
for y in range(3):
 for h in range(2):
  for limit in [1,.20,.10]:
   chosen=[(i,j) for i,j,delta in pairs if delta<=limit and xs[i]['label']==y and cue(xs[i]['hypothesis'])==h]
   row=dict(y=y,h=h,max_shift=limit,pairs=len(chosen),cases=2*len(chosen),originals=sum(x['label']==y and cue(x['hypothesis'])==h for x in xs))
   print(*row.values());out.append(row)
table('support',out)
