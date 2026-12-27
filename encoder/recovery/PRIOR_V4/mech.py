from screen import *
from collections import Counter
new={};seen={key(v['title']) for v in json.loads((base/'records.json').read_text(encoding='utf8'))}
log=[]
for f in sorted((base/'mechanisms').glob('*.json')):
 d=json.loads(f.read_text())
 log.append(dict(query=d['query'],source=f.stem,returned=len(d['results'])))
 for x in d['results']:
  t=x['title'] or '';k=key(t)
  if not k or k in seen:continue
  ab=abstract(x);m=marks(t+' '+ab);v=new.setdefault(k,dict(num=len(new)+1,title=t,year=x['publication_year'],url=x['doi'] or x['id'],oa=(x['open_access'] or {}).get('oa_url'),flags=m,screened=len(ab)>=200,selected=screen(m) and len(ab)>=200,queries=[]))
  v['queries'].append(f.stem)
write('mechanisms.csv',list(new.values()));write('more_queries.csv',log)
print(len(log),sum(x['returned'] for x in log),len(new),sum(x['screened'] for x in new.values()),sum(x['selected'] for x in new.values()))
if __name__=='__main__':
 import fetch_focus
 fetch_focus.a=[dict(v,links=[v['url']]) for v in new.values()]
 for j in [4,5,269,292]+[v['num'] for v in new.values() if 'CoopQ:' in v['title']]:
  if not (base/'focus'/f'{j+2000}.txt').exists():
   fetch_focus.a=[{}]*2000+fetch_focus.a
   fetch_focus.get(j+2000)
   fetch_focus.a=fetch_focus.a[2000:]

