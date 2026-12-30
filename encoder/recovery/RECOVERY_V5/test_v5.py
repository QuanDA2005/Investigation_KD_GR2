import study as g
from study import r,torch,np,Path
import tempfile,unittest,zipfile,json
from unittest.mock import patch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast,RobertaConfig,RobertaForSequenceClassification
class Tests(unittest.TestCase):
 def test_protocol(self):
    self.assertEqual(len(set(map(tuple,g.KEEP.values()))),8)
    self.assertTrue(all(len(k)==8 for k in g.KEEP.values()))
    self.assertEqual(g.KEEP['even'],r.candidate_masks()['even'])
    self.assertEqual(g.tau([1,2,3],[3,2,1]),-1)
    self.assertIsNone(g.tau([0,0],[1,2]))
    self.assertEqual(len({n+i for n in g.SEEDS for i in range(1000)}),3000)
 def test_selection(self):
    scores={k:dict(acc0=i,nll0=i,acc100=-i,nll100=i,acc1000=i) for i,k in enumerate(g.ORDER)}
    probes={k:1 for k in g.ORDER};q=g.policy(scores,probes)
    for row in scores.values():row['acc1000']=-123
    self.assertEqual(q,g.policy(scores,probes))
    self.assertEqual(q['choices']['acc100'],'swap7')
    self.assertEqual(q['choices']['ridge'],'even')
    rr=g.compare(q,{n:[[int(n=='swap7')]*10] for n in g.ORDER})
    self.assertEqual(rr[2]['regret_pp'],0)
    self.assertEqual(rr[0]['regret_pp'],100)
 def test_archive(self):
    f=next((g.V2/'evidence').glob('KD_*/GR2_KD_SEND_3seeds*.zip'),None)
    if not f:self.skipTest('Not shipped to PC')
    with tempfile.TemporaryDirectory(dir=g.ROOT) as t,zipfile.ZipFile(f) as z,patch.object(g,'OUT',Path(t)/'out'),patch.object(g.v,'OLD',Path(t)):
        for k in z.namelist():
            if k.startswith(('reference/','suffix_full_ce_s42/','even_full_ce_s42/')):
                assert '..' not in k and ':' not in k
                z.extract(k,t)
        args=r.parse_args(['--project',t])
        for n in ('suffix','even'):g.stats(n,42,g.v.cached('reference'),args)
        self.assertAlmostEqual(g.read(g.OUT/'stats/suffix_42.json')['acc1000'],.831)
 def test_workflow(self):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=g.ROOT) as tmp,patch.object(g,'OUT',Path(tmp)/'out'),patch.object(g,'ROOT',Path(tmp)):
        p=Path(tmp);m=p/'model'
        for file in ['study.py','reserve.py']:(p/file).write_bytes((Path(__file__).parent/file).read_bytes())
        model=RobertaForSequenceClassification(RobertaConfig(vocab_size=16,hidden_size=12,num_hidden_layers=12,num_attention_heads=3,intermediate_size=18,max_position_embeddings=64,num_labels=3,id2label={0:'contradiction',1:'entailment',2:'neutral'}))
        model.save_pretrained(m)
        backend=Tokenizer(WordLevel({'<unk>':0,'<pad>':1,'a':2,'b':3},unk_token='<unk>'));backend.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',pad_token='<pad>');tok.save_pretrained(m)
        fit=[dict(id=str(i),premise='a',hypothesis='b',label=i%3,genre='x',split='fit') for i in range(8)]
        val=[dict(x,id='s'+x['id'],premise='b',split='selector_val') for x in fit]
        held=[dict(x,id='r'+x['id'],premise='b a',split='reserve_v5') for x in fit]
        args=r.parse_args(['--project',tmp,'--device','cpu','--batch','2','--accum','1','--max-length','12','--budgets','1','2'])
        ref=r.score_model(model,tok,[0,1,2],val,args,p/'ref')
        g.probe(m,fit,val,args)
        with self.assertRaises(ValueError):g.evaluate(args,m,val,ref,held,'swap7',2042)
        g.run_one(args,m,fit,val,ref,'swap7',2042)
        g.run_one(args,m,fit,val,ref,'swap7',2042)
        for i,n in enumerate(g.ORDER):
            r.atomic_json(g.OUT/'stats'/f'{n}_42.json',dict(mask=n,seed=42,training_s=0,peak_bytes=None,reused=False,acc0=i,nll0=i,p50_ms=1,acc100=i,nll100=i))
        g.lock_choices()
        g.evaluate(args,m,val,ref,held,'swap7',2042)
        self.assertEqual(len(g.read(g.OUT/'held/swap7_2042.json')['correct']),8)
        for n in g.ORDER:
            if n!='swap7':r.atomic_json(g.OUT/'held'/f'{n}_2042.json',dict(mask=n,seed=2042,accuracy=.5,nll=1,seconds=1,correct=[1,0]*4))
        g.export()
        with zipfile.ZipFile(next(p.glob('RECOVERY_SEND*.zip'))) as z:
            self.assertIsNone(z.testzip());self.assertIn('comparison.csv',z.namelist())
            self.assertFalse(any(k.endswith('.pt') or 'predictions.jsonl' in k for k in z.namelist()))
if __name__=='__main__':unittest.main(verbosity=2)
