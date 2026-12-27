from sources import *
def cited(doi):
 try:
  url='https://api.openalex.org/works/'
  r=requests.get(url+'https://doi.org/'+doi,timeout=12);r.raise_for_status()
  a=r.json()
  s=requests.get(url.rstrip('/'),params={'filter':'cites:'+a['id'].split('/')[-1],'search':'pruning OR representation','select':'title,doi,open_access','per_page':20},timeout=15)
  s.raise_for_status()
  return dict(title=a['title'],results=s.json()['results'])
 except Exception as e:return str(e)[:180]
q=['"instance" "representation similarity" pointwise nearest neighbors CKA local representation alignment','BERT pruning compressed "probes" linguistic knowledge layerwise representations NLI','"negative flips" pruning encoder distillation model compatibility','"representational similarity" knowledge distillation preservation GLUE compressed BERT']
d=['10.18653/v1/2021.emnlp-main.832','10.18653/v1/2022.acl-long.107','10.18653/v1/D19-1441','10.48550/arxiv.2012.11881']
with ThreadPoolExecutor(6) as pool:
 a=dict(zip(d,pool.map(cited,d)))
 b=dict(zip(q,pool.map(search,q)))
(base/'forward.json').write_text(json.dumps(dict(citing=a,search=b),indent=2))
for k,v in a.items():print(k,v.get('title') if isinstance(v,dict) else v)
for k,v in b.items():print(k,len(v))


