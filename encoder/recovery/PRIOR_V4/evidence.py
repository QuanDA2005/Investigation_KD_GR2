from screen import *
import csv
rows=json.loads((base/'records.json').read_text(encoding='utf8'))
stage={1:'Abstract + publisher page only',4:'abstract only',47:'abstract only'}
for k in [9,20,58,67,137,149,230,335,340,597,2004,2269,14,61,73,94,202]:
 stage[k]='checked method or result passages'
for k in [10,19,23,28,35,52,63,74,90,96,99,100,139,224,229,246,251,312,2005,2007,2292,2,3,13,29,34,41,68,106,110,123,127,129,134,156,168,176,178,199,212,227,235,247,279,283,285,314,316,319,361,365,381,388]:
 stage[k]='screened excerpts'
focus=[]
for p in sorted((base/'focus').glob('*.json'),key=lambda p:int(p.stem)):
 v=json.loads(p.read_text());i=v['num']
 if 'sha256' not in v:continue
 import hashlib
 assert hashlib.sha256(p.with_suffix('.pdf').read_bytes()).hexdigest()==v['sha256']
 t=' '.join(p.with_suffix('.txt').read_text(encoding='utf8').split())
 match=re.search(r'arXiv:\d+[.]\d+v\d+.{0,26}',t) if 'arxiv.org' in v['pdf'] else None
 notice='preprint only, header 2027' if 'ICLR 2027' in t[:200] else ''
 focus.append(dict(num=i,title=v['title'],url=v['pdf'],level=stage.get(i,'pdf collected, manual review pending'),version=match[0].split(' PAGE')[0] if match else 'source as linked',note=notice,pages=v['pages'],sha256=v['sha256']))
write('pdf_inventory.csv',focus)
print(len(focus),collections.Counter(x['level'] for x in focus))
skip={6,8,11,12,17,21,25,27,30,32,37,40,43,45,46,50,51,53,64,70,72,77,79,80,82,85,88,89,93,102,105,108,111,118,125,128,130,131,138,141,142,143,148,151,158,161,162,163,166,167,170,173,180,181,182,184,185,189,191,194,195,197,200,205,206,208,210,219,223,225,228,231,232,233,238,239,244,248,249,252,253,254,256,258,263,266,267,269,270,278,280,284,286,289,290,291,293,294,296,300,302,303,304,309,310,311,313,322,324,328,332,336,339,345,350,351,353,356,360,364,370,372,373,374,378,380,383,384,385,386,387,391,392,393,394,395}
chosen=[]
for r in rows[:396]:
 i=r['num']
 if i in skip:continue
 # Machine extraction only. Copy short locating cues into the local reading queue, not author claims.
 ss=re.split(r'(?<=[.!?])\s+',r['abstract'])
 def cue(pat):
  s=next((x for x in ss if re.search(pat,x,re.I)),'')
  return ' '.join(s.split()[:22])
 chosen.append(dict(id=i,title=r['title'],year=r['year'],url=r['url'],topic=r['theme'],flags=r['flags'],status=stage.get(i,'title + machine screen'),method_cue=cue(r'propos|introduc|develop|present|our (?:approach|method)|investigate|we study|we evaluate'),result_cue=cue(r'results?|we (?:show|find|observe|demonstrate)|outperform|empirically|achieves'),query=' '.join(r['queries'])))
write('reading_queue.csv',chosen)
print(len(chosen),collections.Counter(x['topic'] for x in chosen))
print('queries',len(set(v['id'] for v in rows)))
print('2027 flags',[r['num'] for r in focus if r['note']])
print('s1',len(set([r['url'] for r in rows])))

