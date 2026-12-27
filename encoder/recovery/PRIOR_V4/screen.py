from pathlib import Path
import csv,re,json,unicodedata,collections
base=Path(__file__).resolve().parent
concepts={
'C':r'layer[- ](?:wise )?(?:prun|dropp|remov|skipp|reduc|collaps|eliminat|delet)|(?:prun\w*|remov\w*|dropp\w*) (?:entire |transformer |redundant |unimportant )?(?:block|layer)|depth pruning|truncat\w* (?:transformer|layer)|block pruning',
'P':r'\bprun|structured sparsity|model compression|compressed models?|\bquantiz',
'G':r'representation(?:al)? (?:similarity|alignment|distillation|preservation|geometry|matching|transfer)|\bCKA\b|\bPNKA\b|kernel alignment|similarity.preserv|relational (?:knowledge|distill)|hidden.state (?:matching|alignment)|model stitching|relational alignment|feature distillation',
'E':r'negative flip|prediction (?:change|flip|disagreement|churn|shift|consistency)|regression.free|regression bug|prediction loyalty|model regression|backward compatib|individual examples|disparate impact|pruning.identified|error transfer|prediction stability',
'R':r'recover\w*|fine.tun\w* after prun|compensation|reconstruction|retraining|activation alignment',
'D':r'\bdistill|\bkd\b|teacher.student',
'W':r'instance.wise|per.instance|sample.wise|sample.specific|sample.level|instance.level|per.example|sample selection|reweight|re.weight|data selection|teacher confidence|teacher error|incorrect teacher|teacher mistakes|teacher is wrong|teacher.{0,12}(?:correct|wrong)|gradient conflict|selective (?:knowledge|distillation)|adaptive (?:knowledge distillation|distillation)|hard examples|negative transfer|student difficulty|teacher reliability|instance.adaptive|example selection|example.weight',
'B':r'\b(?:[a-z]*bert[a-z]*|glue|mnli|nli|roberta|qqp|snli)\b|language understanding|language encoders?',
'H':r'linear prob|classifier head|classification head|output head|frozen encoder|head.only|layer.wise prob|linear readout|probing classifi',
'L':r'language model|\bllms?\b|transformer|language understanding|\bnlp\b',
}
def key(t):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',t.lower()))
def marks(t):return ''.join(k for k,v in concepts.items() if re.search(v,t,re.I))
def abstract(x):
 inv=x.get('abstract_inverted_index') or {}
 return ' '.join(w for _,w in sorted((i,w) for w,pos in inv.items() for i in pos))
def tag(t):
 if 'E' in t:return 'changes'
 if 'W' in t and 'D' in t:return 'targeting'
 if 'C' in t:return 'depth'
 if 'G' in t and 'D' in t:return 'geometry_KD'
 if 'G' in t or 'H' in t:return 'similarity'
 if 'P' in t:return 'compression'
 return 'other_KD'
def screen(t):
 return ('C' in t and any(k in t for k in 'RBLPG')) or ('P' in t and any(k in t for k in 'EGBH')) or ('D' in t and any(k in t for k in 'WGEHB')) or ('G' in t and any(k in t for k in 'ELH')) or ('E' in t and 'L' in t) or ('H' in t and 'B' in t)
def write(name,items):
 with (base/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def main():
 seen={};queries=[];raw=0
 for f in sorted((base/'metadata').glob('*.json')):
  d=json.loads(f.read_text(encoding='utf8'));raw+=len(d['results'])
  queries.append(dict(source=f.stem,query=d['query'],seed=d.get('seed',{}).get('title',''),returned=len(d['results']),total=d['total']))
  for x in d['results']:
   title=' '.join((x['title'] or '').split());k=key(title)
   if not k:continue
   a=abstract(x);url=x['doi'] or x['id']
   rec=seen.setdefault(k,dict(title=title,year=x['publication_year'],url=url,oa=(x['open_access'] or {}).get('oa_url'),id=x['id'],queries=[],abstract='',links=[]))
   rec['queries'].append(f.stem)
   if url not in rec['links']:rec['links'].append(url)
   if len(a)>len(rec['abstract']):rec['abstract']=a
   if not rec['oa']:rec['oa']=(x['open_access'] or {}).get('oa_url')
 out=[]
 for k,row in sorted(seen.items()):
  t=marks(row['title']+' '+row['abstract']);strong=marks(row['title'])
  score=sum(w*(int(k in t)+int(k in strong)) for k,w in zip('CPGERDWBHL',[4,1,4,6,1,2,5,2,4,1]))
  row.update(flags=t,theme=tag(t),priority=score,screened=len(row['abstract'])>=200,selected=screen(t) and len(row['abstract'])>=200)
  out.append(row)
 out.sort(key=lambda r:(not r['selected'],-r['priority']))
 for i,v in enumerate(out,1):v['num']=i
 (base/'records.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
 public=[]
 for v in out:
  d={k:v[k] for k in ('num','title','year','theme','flags','screened','selected','url','oa','id')}
  d['sources']=' '.join(v['queries']);d['abstract_chars']=len(v['abstract']);d['versions']=' '.join(v['links'])
  public.append(d)
 write('index.csv',public);write('queries.csv',queries)
 print(len(queries),raw,len(out),sum(x['screened'] for x in out),collections.Counter(x['theme'] for x in out if x['selected']))
if __name__=='__main__':main()
