"""No model imports. Pairing uses labels and input only, never model predictions."""
import re,hashlib,statistics as st,collections,math
def words(x):return set(re.findall(r'[a-z]+|[0-9]+',x.lower().replace("n't"," not")))
def cue(x):return int(bool(words(x)&set('no not never neither nobody nothing nowhere none nor without'.split())))
def overlap(p,h):return len(p&h)/max(1,len(h))
def match(xs):
 groups=collections.defaultdict(list)
 ps=[words(x['premise']) for x in xs];hs=[words(x['hypothesis']) for x in xs]
 for i,x in enumerate(xs):
  if not ps[i] or not hs[i]:continue
  groups[x['label'],cue(x['hypothesis']),x['genre']].append(i)
 out=[]
 for key,g in sorted(groups.items()):
  g.sort(key=lambda i:xs[i]['id'])
  used=set()
  for i in g:
   if i in used:continue
   def cost(j):
    delta=max(abs(overlap(ps[i],hs[i])-overlap(ps[j],hs[i])),abs(overlap(ps[j],hs[j])-overlap(ps[i],hs[j])))
    length=abs(math.log(len(ps[i])/len(ps[j])))+abs(math.log(len(hs[i])/len(hs[j])))
    return delta+.04*length,delta,j
   candidates=[cost(j) for j in g if j!=i and j not in used and ps[i]!=ps[j] and hs[i]!=hs[j]]
   if not candidates:continue
   _,delta,j=min(candidates)
   used.update([i,j]);out.append((i,j,delta))
 return out
def quad(xs,i,j):
 return [dict(premise=xs[a]['premise'],hypothesis=xs[b]['hypothesis']) for a,b in ((i,i),(j,j),(i,j),(j,i))]
def score(z):return z[0]-.5*(z[1]+z[2])
def interaction(a):return .5*(a[0]+a[1]-a[2]-a[3])
def band(teacher,control):
 return min(max(0,teacher),max(0,control))
def penalty(target,student):
 x=max(0,target-student) if target>0 else 0.
 return .5*x*x if x<1 else x-.5
def loss_torch(student4,scale,target,torch):
 # student4 [pairs,4,3] ordered ii,jj,ij,ji. scale is precomputed, detached.
 z=student4.float()
 m=(z[...,0]-.5*(z[...,1]+z[...,2]))/scale.detach().clamp_min(1e-6)
 a=(m[:,0]+m[:,1]-m[:,2]-m[:,3])*.5
 t=target.detach()
 d=(t-a).relu()
 return (torch.where(d<1,.5*d.square(),d-.5)*(t>0).float()).mean()
