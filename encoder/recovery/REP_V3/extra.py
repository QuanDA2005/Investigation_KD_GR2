from sources import *
more=dict(point='2305.19294',cluster='https://aclanthology.org/2021.blackboxnlp-1.42.pdf',retain='https://aclanthology.org/2023.emnlp-main.79.pdf',mipic='https://aclanthology.org/2026.findings-acl.676.pdf',fuse='2612.19916',reading='2611.31496',large='2002.11794',nsa='https://dl.acm.org/doi/pdf/10.1145/3711896.3737065',jd='https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.176521375.51813685/v1',lagr='https://link.springer.com/content/pdf/10.1007/978-981-92-3520-9_23.pdf',positive=papers['focal'])
ledger=json.loads((base/'index.json').read_text())
with ThreadPoolExecutor(5) as pool:
 for k,u,status in pool.map(fetch,more.items()):
  ledger[k]=dict(url=u,status=status)
  if status=='ok':
   p=base/(k+'.pdf')
   with fitz.open(p) as doc:
    txt=''.join('\nPAGE '+str(i+1)+'\n'+page.get_text() for i,page in enumerate(doc))
    p.with_suffix('.txt').write_text(txt,encoding='utf8')
    ledger[k].update(pages=len(doc),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    print(k,ascii(txt[8:145]),flush=True)
  else:print(k,status,flush=True)
(base/'index.json').write_text(json.dumps(ledger,indent=2))
