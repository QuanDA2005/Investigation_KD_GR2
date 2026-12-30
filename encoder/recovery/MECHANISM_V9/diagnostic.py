from selector import *
from statistics import mean
X=list(csv.DictReader((H/'text_features.csv').open(encoding='utf-8-sig')))
assert [x['id'] for x in X]==[x['id'] for x in F]
co=collections.Counter
arms=['12_ce','8_ce','8_kd','8_gated_kd','6_ce','6_kd','6_gated_kd']
R={(a,s):get(a,s) for a in arms for s in seeds}
for rows in R.values(): assert all((x['id'],x['label'])==(y['id'],y['label']) for x,y in zip(rows,F))
def ok(x):return x['prediction']==x['label']
def margin(x):return x['logits'][x['label']]-max(z for j,z in enumerate(x['logits']) if j!=x['label'])
def pred(a,i):return [R[a,s][i]['prediction'] for s in seeds]
def hit(a,i):return pred(a,i).count(yy[i])
stable=[i for i in I if ok(F[i]) and hit('12_ce',i)==3]
hard=[i for i in stable if sum(hit(a,i) for a in arms[4:])==0]
assert (len(stable),len(hard))==(1444,63)
def loss(i):return (hit('8_kd',i)-hit('6_kd',i))/3
def feats(i):
 r=X[i]
 return {'overall':1,'hyp_neg':r['neg_h'],'neg_xor':r['neg_xor'],'overlap':min(3,int(float(r['overlap'])*4)),'length':int(F[i]['tokens']>=40),'margin':int(margin(F[i])//2),'genre':F[i]['genre'],'number':r['num']}
if __name__=='__main__':
 out=[]
 for label in [-1,0,1,2]:
  ids=[i for i in I if label==-1 or yy[i]==label]
  for name in feats(0):
   for group in sorted(set(feats(i)[name] for i in ids)):
    g=[i for i in ids if feats(i)[name]==group];st=set(g)&set(stable);bad=set(g)&set(hard)
    row=dict(label=label,feature=name,value=group,n=len(g),stable=len(st),persistent=len(bad),risk=round(100*len(bad)/max(1,len(st)),2),avg_margin=round(mean(margin(F[i]) for i in g),2),gap8_6kd=round(100*mean(loss(i) for i in g),2))
    for a in arms:row[a]=round(100*sum(hit(a,i) for i in g)/(3*len(g)),2)
    out.append(row)
    if label in (-1,0) and name not in ['genre','neg_xor']: print(*list(row.values())[:12])
 table('groups',out)
 for y in range(3):
  print('hard',y,co(j for i in hard if yy[i]==y for a in arms[4:] for j in pred(a,i)), 'same',sum(len(set(j for a in arms[4:] for j in pred(a,i)))==1 for i in hard if yy[i]==y))
  for a in ['8_kd','6_kd','6_ce']:
   print(y,a,[round(sum(pred(a,i).count(j) for i in I if yy[i]==y)/3,2) for j in range(3)])
 print('margin example');xs=source()
 for i in sorted([i for i in hard if yy[i]==0],key=lambda i:-margin(F[i]))[:12]:print(i,round(margin(F[i]),1),xs[i]['premise'][:150],'//',xs[i]['hypothesis'],pred('6_kd',i))
