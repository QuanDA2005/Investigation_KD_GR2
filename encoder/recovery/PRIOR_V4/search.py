"""Public text and citation search. Raw metadata stays local."""
import requests,json,pathlib,time,re,hashlib,concurrent.futures
p=pathlib.Path(__file__).resolve().parent
cache=p/'metadata';cache.mkdir(exist_ok=True)
qs={
'cut':['"layer pruning" BERT "fine-tuning" layer selection','"layer dropping" RoBERTa truncation GLUE','"layer pruning" recovery fine-tuning recoverability','"layer pruning" "distillation" recovery pruning layers','"layer pruning" "hidden states" stitching reconstruction'],
'probe':['"intermediate representations" "probing" layer redundancy BERT early exit','"representation similarity" pruning BERT compression CKA','"representation" "pruning" layer redundancy CKA compression','"representation similarity" "model stitching" functional similarity','"representation similarity" instance local pointwise alignment'],
'errors':['"negative flips" model updates regression distillation','"model compression" prediction flips errors disagreement pruning','"model compression" "forget" pruning robustness individual examples','"pruning" compression "disparate" impact fairness generalization','"knowledge distillation" errors "teacher" wrong samples teacher correct'],
'KD':['"knowledge distillation" adaptive "sample-wise" weighting','"knowledge distillation" instance-wise teacher student difficulty example selection','"selective knowledge distillation" teacher predictions confidence','"knowledge distillation" teacher errors correction wrong predictions','"knowledge distillation" gradient conflict teacher student cross entropy','"knowledge distillation" sample selection influence teacher utility'],
'geometry':['"knowledge distillation" "relational" similarity preserving representation student','"relational knowledge distillation" local neighbors graph neighborhood','"knowledge distillation" "CKA" intermediate hidden layers BERT','"knowledge distillation" representation alignment layers matching NLP BERT','"pruning" "feature reconstruction" layer activation repair calibration'],
'method':['"model compression" knowledge distillation pruning "recovery" data selection','"pruning" data selection post pruning recovery language model','"layer pruning" distillation projection hidden activation alignment','"knowledge distillation" pruning teacher compressed negative transfer BERT','"pruning" "recoverability" layer compensation fine tuning','"knowledge distillation" "counterfactual" teacher student sample weights','"distillation" "negative flips" backward compatible model updates','"model compression" "prediction consistency" flip rate disagreement quantization']}
seeds=['10.18653/v1/2021.blackboxnlp-1.42','10.18653/v1/2021.emnlp-main.832','10.18653/v1/2021.acl-long.515','10.18653/v1/2022.acl-long.107','10.48550/arxiv.2305.19294','10.48550/arxiv.1911.05248','10.48550/arxiv.2004.03844','10.18653/v1/2023.eacl-main.129','10.18653/v1/2024.findings-acl.132','10.18653/v1/2025.emnlp-main.385','10.18653/v1/2026.acl-long.1509','10.18653/v1/2026.findings-acl.676']
endpoint='https://api.openalex.org/works'
def get(url,params):
 for i in range(3):
  try:
   res=requests.get(url,params=params,timeout=22)
   res.raise_for_status();return res.json()
  except Exception as ex:
   if i==2:raise
   time.sleep(2+i)
def fetch(job):
 k,topic,query=job;f=cache/(k+'.json')
 if f.exists():return
 try:
  info=dict(topic=topic,query=query)
  params={'per_page':50,'select':'id,title,doi,publication_year,abstract_inverted_index,open_access,primary_location,cited_by_count'}
  if topic=='citation':
   seed=get(endpoint+'/https://doi.org/'+query,{'select':'id,title,referenced_works'})
   info['seed']=seed
   params['filter']='cites:'+seed['id'].split('/')[-1]
  else:params['search']=query
  a=get(endpoint,params)
  info.update(results=a['results'],total=a['meta']['count'])
  f.write_text(json.dumps(info),encoding='utf8')
  print(k,len(a['results']),flush=True)
 except Exception as e:print(k,str(e)[:180],flush=True)
if __name__=='__main__':
 jobs=[(k+str(i),k,q) for k,v in qs.items() for i,q in enumerate(v)]+[('cit'+str(i),'citation',q) for i,q in enumerate(seeds)]
 with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,jobs))

