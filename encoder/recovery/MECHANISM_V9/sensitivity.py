from contrast import *
import random
def main():
 xs=source()
 forms=lambda x:set(re.findall("[a-z]+",x.lower().replace("’","'").replace("n't"," not")))
 hs=[forms(x['hypothesis']) for x in xs]; ps=[forms(x['premise']) for x in xs]
 out=[]
 for spec in ['no never nobody nothing','not','no not never','no not never neither nobody nothing nowhere none nor without','no not never neither nobody nothing nowhere none nor without hardly seldom rarely cannot unable lack lacks absent']:
  vocab=set(spec.split())
  for f in ['all','P0','P1','telephone','fiction','travel','slate','government']:
   ids=[i for i in I if yy[i]==0 and (f=='all' or (f=='P0' and not ps[i]&vocab) or (f=='P1' and ps[i]&vocab) or f==F[i]['genre'])]
   groups=[[i for i in ids if bool(hs[i]&vocab)==k] for k in [0,1]]
   if any(not g for g in groups):continue
   row=dict(spec=spec,subgroup=f,n0=len(groups[0]),n1=len(groups[1]))
   for a in ['8_kd','6_kd','6_gated_kd','8_ce','6_ce']:
    for k,g in enumerate(groups):row[a+str(k)]=round(100*mean(hit(a,i)/3 for i in g),3)
   row['contrast']=round(mean(point(i) for i in groups[0])-mean(point(i) for i in groups[1]),3)
   if f=='all' or len(vocab)==10:print(spec[:12],f,*list(row.values())[2:8],row['contrast'])
   out.append(row)
 table('sensitivity',out)
 rows=[]
 for a in ['8_kd','6_kd']:
  for h in (0,1):
   for y in [0,1,2]:
    ids=[i for i in I if marker(i,0)==h and yy[i]==y]
    row=dict(arm=a,H=h,y=y,n=len(ids))
    for j in range(3):row['to'+str(j)]=round(100*sum(pred(a,i).count(j) for i in ids)/len(ids)/3,2)
    print(*row.values());rows.append(row)
 table('directions',rows)
 # Same-margin contrasts additionally partially adjusted for genre, length and lexical overlap.
 rows=[]
 for b in range(4):
  strata=collections.defaultdict(lambda:[[],[]])
  for i in I:
   if yy[i]!=0:continue
   keys=(int(margin(F[i])//2),F[i]['genre'],int(F[i]['tokens']>=40),int(float(X[i]['overlap'])>=.5))
   strata[keys[:b+1]][marker(i,0)].append(i)
  pairs=[p for p in strata.values() if min(map(len,p))>=2]
  total=sum(len(l+r) for l,r in pairs)
  row=dict(keys=b+1,n=total,strata=len(pairs),delta=sum(len(l+r)*(mean(map(point,l))-mean(map(point,r))) for l,r in pairs)/total)
  print(row);rows.append(row)
 table('sensitivity_strata',rows)
 # Check trajectories of the same groups. No classification threshold selection.
 rows=[]
 for a in ['12_ce','8_ce','8_kd','6_ce','6_kd','6_gated_kd']:
  for k in (100,1000):
   for s in seeds:
    r=get(a,s,k)
    for h in [0,1]:
     ids=[i for i in I if marker(i,0)==h and yy[i]==0]
     rows.append(dict(arm=a,k=k,seed=s,h=h,recall=100*mean(ok(r[i]) for i in ids),avg_margin=mean(margin(r[i]) for i in ids)))
   print(a,k,[round(mean(x['recall'] for x in rows if x['arm']==a and x['k']==k and x['h']==h),2) for h in [0,1]])
 table('time',rows)
if __name__=='__main__':main()
