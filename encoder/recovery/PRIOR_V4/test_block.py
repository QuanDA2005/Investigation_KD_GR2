import unittest,sys,tempfile,zipfile
from unittest.mock import patch
import interventions as g
from interventions import np,Path
sys.path.insert(0,str(g.HERE.parent/'REP_V3'))
import run_rep as v
import torch
from transformers import RobertaConfig,RobertaForSequenceClassification
class Checks(unittest.TestCase):
 def test_exact(self):
  a=np.array([[float(2*(i&1)+3*((i>>1)&1)+8*((i&3)==3))] for i in range(16)])
  phi,b=g.effects(a)
  np.testing.assert_allclose(phi[:,0],[6,7,0,0]);np.testing.assert_allclose(b[:,0],[8,0,0,0,0,0])
 def test_groups(self):
  groups=g.folds([{'premise_group':str(i//2)} for i in range(50)])
  self.assertTrue((groups[::2]==groups[1::2]).all())
  x=np.arange(50.)[:,None];y=x[:,0].copy();old=g.crossfit(x,y,groups)
  mask=groups==groups[0];y[mask]+=30
  np.testing.assert_allclose(old[mask],g.crossfit(x,y,groups)[mask])
 def test_factorial(self):
  torch.set_num_threads(2)
  model=RobertaForSequenceClassification(RobertaConfig(vocab_size=24,hidden_size=12,num_hidden_layers=12,num_attention_heads=3,intermediate_size=18,max_position_embeddings=64,num_labels=3)).eval()
  original=list(model.roberta.encoder.layer)
  val=[dict(id=str(i),label=0,premise_group=str(i//2),tokens=5) for i in range(75)]
  def tokenize(tok,rows,*unused):return dict(input_ids=torch.tensor([[0,3+int(x['id'])%16,2] for x in rows]))
  def sample(keep):
   model.roberta.encoder.layer=torch.nn.ModuleList([original[k] for k in keep])
   model.config.num_hidden_layers=len(keep);model.eval()
   z=model(**tokenize(None,val)).logits.detach().numpy()
   return [dict(x,logits=y.tolist(),prediction=int(y.argmax())) for x,y in zip(val,z)]
  ref=sample(range(12))
  for i,x in enumerate(ref):x['label']=val[i]['label']=x['prediction']
  start={n:sample(k) for n,k in v.MASKS.items()}
  sample(range(12))
  def cached(path):
   if path.endswith('step_0'):return start[path.split('_')[0]]
   return [dict(x,prediction=(x['label']+int((int(x['id'])+len(path))%5==0))%3) for x in ref]
  with tempfile.TemporaryDirectory(dir=g.HERE) as tmp,patch.object(g,'HERE',Path(tmp)),patch.object(v,'OUT',Path(tmp)),patch.object(v,'prerequisites',return_value=('path',[],val,ref)),patch.object(v,'cached',cached),patch.object(v.r,'load_model',return_value=(model,None,[0,1,2],None)),patch.object(v.r,'tokenize',tokenize):
   (Path(tmp)/'results').mkdir()
   (Path(tmp)/'results'/'inventory.json').write_text('{}')
   g.main()
   with zipfile.ZipFile(next(Path(tmp).glob('BLOCK_SEND*'))) as z:
    self.assertIsNone(z.testzip());self.assertEqual(len(z.read('scores.csv').splitlines()),49);self.assertEqual(len(z.read('effects.csv').splitlines()),21)
if __name__=='__main__':unittest.main(verbosity=2)
