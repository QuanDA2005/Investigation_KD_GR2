from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,hashlib,json,fitz
base=Path(__file__).resolve().parent/'reading'
base.mkdir(exist_ok=True)
papers=dict(cka='https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf',pkd='https://aclanthology.org/D19-1441.pdf',tiny='https://aclanthology.org/2020.findings-emnlp.372.pdf',rkd='1904.05068',sp='1907.09682',cka_limits='2210.16156',stitch='2106.07682',linear='2202.10054',sirius='2611.26339',acc='2407.09141',loop='2610.25679',depth='2105.14839',bansal='https://aclanthology.org/2021.acl-long.515.pdf',distil='1910.01108',contrast='1910.10699',geom='2108.01661',pie='1911.05248',patient='1908.09355',focal='https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf')
queries=['layer pruning CKA representation similarity transformer pruning preservation','BERT compression representation similarity pruning CKA distillation','layer pruning classifier head only fine tuning BERT layer dropping probe','representation preservation model compression pruning error flips knowledge distillation']
def fetch(item):
 k,u=item
 if not u.startswith('https://'):u='https://arxiv.org/pdf/'+u
 p=base/(k+'.pdf')
 try:
  if not p.exists():
   res=requests.get(u,timeout=25);res.raise_for_status()
   assert res.content.startswith(b'%PDF');p.write_bytes(res.content)
  return k,u,'ok'
 except Exception as e:return k,u,str(e)[:120]
def search(q):
 try:
  resp=requests.get('https://api.openalex.org/works',params={'search':q,'per_page':15,'select':'title,doi,open_access'},timeout=15)
  resp.raise_for_status();return resp.json()['results']
 except Exception as e:return str(e)[:150]
if __name__=='__main__':
 papers.update(effective='2405.17081',sglp='2410.14720',pea='2506.04513',shinde='https://raw.githubusercontent.com/mlresearch/v326/main/assets/shinde26a/shinde26a.pdf',gptailor='https://proceedings.iclr.cc/paper_files/paper/2026/file/5c99f2254833533c2a8ca0e0be04d77e-Paper-Conference.pdf',bert='https://aclanthology.org/2025.acl-long.1067.pdf',match='https://proceedings.iclr.cc/paper_files/paper/2025/file/2fb462e23667ad5e6471a4e9af8e4774-Paper-Conference.pdf',undiv='2012.11881',layer='https://aclanthology.org/2024.findings-emnlp.372.pdf',ghost='2605.15491',useful='2609.39259',gradmap='2602.14649',spsr='https://aclanthology.org/2026.findings-emnlp.1057.pdf',truth='2310.01382',probe='https://aclanthology.org/D19-1275.pdf')
 queries += ['"pruning" "representation similarity" BERT layer removal compression', '"compressed models" "representation" pruning alignment compressed uncompressed examples prediction','"layer pruning" "recovery" "hidden states" distillation transformer']
 papers.pop('focal',None)
 ledger={}
 with ThreadPoolExecutor(5) as pool:
  for k,u,status in pool.map(fetch,papers.items()):
   ledger[k]=dict(url=u,status=status)
   if status=='ok':
    p=base/(k+'.pdf')
    with fitz.open(p) as doc:
     txt=''.join('\nPAGE '+str(i+1)+'\n'+page.get_text() for i,page in enumerate(doc))
     p.with_suffix('.txt').write_text(txt,encoding='utf8')
     ledger[k].update(pages=len(doc),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
     print(k,ascii(txt[8:115]),flush=True)
   else:print(k,status,flush=True)
  (base/'index.json').write_text(json.dumps(ledger,indent=2))
  (base/'search.json').write_text(json.dumps(dict(zip(queries,pool.map(search,queries))),indent=2))

