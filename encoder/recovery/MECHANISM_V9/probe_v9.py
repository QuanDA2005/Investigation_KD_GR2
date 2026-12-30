"""Read-only V8 inference. Checkpoint files must be the user's own V8 runs."""
from pathlib import Path
import json,sys,hashlib,os,gc,time,zipfile,csv,io,argparse
from pair_core import *
H=Path(__file__).resolve().parent
V=H.parent
src=V.parent/'studies/clean_selection_ce_v1'
runs=V/'COMPAT_V8/runs_v8'
def read(p):return json.loads(p.read_bytes())
def check(c,msg):
 if not c:raise ValueError(msg)
def table(rows):
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return f.getvalue()
def summary(rows,names):
 out=[]
 for y in range(3):
  for h in range(2):
   for lim in [1,.2,.1]:
    sub=[r for r in rows if r['label']==y and r['cue']==h and r['shift']<=lim]
    if not sub:continue
    for name in names:
     vals=[r[name] for r in sub]; ref=[r['F'] for r in sub]
     out.append(dict(label=y,cue=h,max_shift=lim,n=len(sub),model=name,signed_mean=st.mean(vals),
      mean_abs_gap_F=st.mean(abs(a-b) for a,b in zip(vals,ref)),positive_fraction=st.mean(a>0 for a in vals)))
 return out
def main(mode):
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
 sys.path.insert(0,str(V))
 import run_study as r
 torch=r.torch
 torch.set_num_threads(4)
 plan=read(runs/'plan.json')
 check(plan['source']==read(V/'COMPAT_V8/v2_lock.json')['inputs'],'wrong V8 plan')
 check(plan['source']['selector']=='605f4dd9d8fdd001bb881428e29a0a0a0a316107f403f64b687e50f96a5ce4e3','wrong selector')
 for p in [V/'run_study.py',V/'study_core.py',V/'baseline/experiment.py',V/'baseline/research_core.py',V/'baseline/artifact_contract.py']:
  check(r.file_digest(p)==plan['code'][p.name],str(p))
 xs=r.load_rows(src/'data','selector_val');modelpath=src/'warmup_full/model'
 check(r.rows_digest(xs)==plan['source']['selector'] and r.model_digest(modelpath)==plan['source']['source'],'source change')
 seeds=[12042] if mode=='pilot' else [12042,14042,16042]
 names=['F']+[a+'_s'+str(s) for s in seeds for a in ('12_ce','8_kd','6_kd')]
 pairs=match(xs);print('Selector pairs',len(pairs),flush=True)
 check(len(pairs)==993,'Unexpected pairing. Check code and inputs.')
 for name in names[1:]:
  run=runs/name
  for file in ['resume.pt','complete.json','contract.json','step_1000/predictions.jsonl','step_1000/metrics.json']:
   if not (run/file).is_file():raise FileNotFoundError(str(run/file))
  check(read(run/'complete.json')['step']==1000,'incomplete')
 check(torch.cuda.is_available(),'CUDA unavailable')
 print('CHECK OK',torch.cuda.get_device_name(0),flush=True)
 if mode=='check':return
 started=time.time()
 rows=[dict(i=i,j=j,label=xs[i]['label'],cue=cue(xs[i]['hypothesis']),shift=gap) for i,j,gap in pairs]
 meta=dict(mode=mode,selector=plan['source']['selector'],seeds=seeds,official_test=False,versions=[str(torch.__version__),str(r.transformers.__version__)],models={})
 for name in names:
  print('Reading',name,flush=True)
  model,tok,order,_=r.load_model(modelpath,0,'suffix','cpu')
  if name!='F':
   run=runs/name;depth=int(name.split('_')[0]);r.apply_mask(model,list(range(depth)),'full')
   contract=read(run/'contract.json')
   with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
    state=torch.load(run/'resume.pt',map_location='cpu',weights_only=True)
   check(state['step']==1000 and state['contract']==contract and contract['selector']==plan['source']['selector'] and contract['initializer']==plan['source']['source'] and contract['keep']==list(range(depth)) and name==f"{depth}_{contract['objective']}_s{contract['seed']}",'run mismatch')
   model.load_state_dict(state['model'],strict=True);del state
  else:run=runs/'12_ce_s12042'
  step=run/('step_0' if name=='F' else 'step_1000')
  check(r.file_digest(step/'predictions.jsonl')==read(step/'metrics.json')['predictions_sha256'],'prediction mismatch')
  orig=[json.loads(x) for x in (step/'predictions.jsonl').read_bytes().splitlines()]
  check([x['id'] for x in orig]==[x['id'] for x in xs],'ID mismatch')
  model.to('cuda').eval()
  if name=='F':
   lengths=[len(tok.encode(x['premise'],add_special_tokens=False)) for x in xs]
   tails=[len(tok.encode(x['hypothesis'],add_special_tokens=False)) for x in xs]
   special=tok.num_special_tokens_to_add(pair=True)
   for rec in rows:
    i,j=rec['i'],rec['j']
    rec['truncated']=int(max(lengths[i],lengths[j])+max(tails[i],tails[j])+special>192)
  def forward(data):
   with torch.inference_mode():
    inp=r.tokenize(tok,data,192,'cuda')
    return model(**inp).logits[:,order].float().cpu().tolist()
  diffs=[]
  for k in range(0,32,4):
   diffs.extend(abs(a-b) for z,x in zip(forward(xs[k:k+4]),orig[k:k+4]) for a,b in zip(z,x['logits']))
  check(max(diffs)<.01,'replay drift '+str(max(diffs)))
  sd=st.pstdev(score(x['logits']) for x in orig)
  check(math.isfinite(sd) and sd>1e-6,'bad scale')
  meta['models'][name]=dict(sd=sd,max_diff_32=max(diffs))
  for k in range(0,len(pairs),2):
   small=pairs[k:k+2]
   crossed=[q for i,j,_ in small for q in quad(xs,i,j)[2:]]
   cross=list(map(score,forward(crossed)))
   for m,(i,j,_) in enumerate(small):
    a,b=[score(orig[u]['logits']) for u in (i,j)]
    raw=interaction([a,b,*cross[2*m:2*m+2]])
    check(math.isfinite(raw),'nonfinite')
    rows[k+m][name]=raw/sd
    rows[k+m][name+'_raw']=raw
    rows[k+m][name+'_correct']=sum(orig[u]['prediction']==orig[u]['label'] for u in (i,j))
   if k%200==0:print(name,k,'/',len(pairs),flush=True)
  del model;gc.collect();torch.cuda.empty_cache()
 meta['seconds']=time.time()-started
 dest=H/f'V9_PROBE_{mode}_{time.time_ns()}.zip'
 with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as w:
  w.writestr('pairs.csv',table(rows));w.writestr('summary.csv',table(summary(rows,names)))
  w.writestr('meta.json',json.dumps(meta,indent=2))
  for nm in ['probe_v9.py','pair_core.py']:w.write(H/nm,nm)
 with zipfile.ZipFile(dest) as w:check(w.testzip()==None,'zip failed')
 print('SEND',dest)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','pilot','all']);main(p.parse_args().mode)
