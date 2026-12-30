import pc as c
from pc import torch,r,np,Path
import tempfile,unittest,zipfile
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast,RobertaConfig,RobertaForSequenceClassification
class Tests(unittest.TestCase):
 def test_masks(self):
    self.assertEqual(len(set(c.keys()+[c.both(*p) for p in c.pairs])),45)
    self.assertTrue(all(len(c.both(*p))==8 and tuple(sorted(c.both(*p)))==c.both(*p) for p in c.pairs))
 def test_identity(self):
    rng=np.random.default_rng(42)
    z={k:rng.normal(size=(15,3)) for k in c.keys()};y=np.eye(3)[np.arange(15)%3]
    l,q,x=c.score(z,y)
    for p in c.pairs:
        self.assertAlmostEqual(q[p],l[p]+x[p])
        z[c.both(*p)]=z[c.plus(p[0])]+z[c.minus(p[1])]-z[c.base]
    result=c.summarize(z,y,c.choose(z,y),l,q,x)
    self.assertLess(result['rules']['matched']['mae'],1e-10)
    self.assertAlmostEqual(result['rules']['matched']['gap'],0.)
 def test_ridge(self):
    rng=np.random.default_rng(42)
    for n in (5,17):
        x=rng.normal(size=(n,8));t=rng.normal(size=(7,8));y=np.arange(n)%3
        yy=np.eye(3)[y];mu=x.mean(0);xc=x-mu
        g=xc.T@xc
        expected=(t-mu)@np.linalg.solve(g+.1*np.trace(g)/8*np.eye(8),xc.T@(yy-yy.mean(0)))+yy.mean(0)
        np.testing.assert_allclose(c.ridge(x,y,t),expected,atol=1e-9)
 def test_pipeline(self):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=c.H) as t:
        p=Path(t);m=p/'model';root=p/'out';root.mkdir()
        model=RobertaForSequenceClassification(RobertaConfig(vocab_size=16,hidden_size=12,num_hidden_layers=12,num_attention_heads=3,intermediate_size=18,max_position_embeddings=64,num_labels=3,id2label={0:'contradiction',1:'entailment',2:'neutral'}))
        model.save_pretrained(m)
        backend=Tokenizer(WordLevel({'<unk>':0,'<pad>':1,'a':2,'b':3},unk_token='<unk>'));backend.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',pad_token='<pad>');tok.save_pretrained(m)
        fit=[dict(id=str(i),premise='a '+str(i),hypothesis='b',label=i%3,genre='x',split='fit') for i in range(16)]
        val=[dict(x,id='s'+x['id'],premise='b '+x['id'],split='selector_val') for x in fit[:6]]
        args=r.parse_args(['--project',t,'--device','cpu','--batch','4','--accum','1','--max-length','12','--budgets','1','2'])
        ref=r.score_model(model,tok,[0,1,2],val,args,p/'ref')
        dec=c.generate(m,fit,args,root,8,8)
        self.assertEqual(len(list((root/'probes').glob('*.json'))),45)
        self.assertEqual(dec,c.generate(m,fit,args,root,8,8))
        self.assertEqual(len(c.read(root/'audit.json')['common_endpoint']),4)
        prev=c.H
        try:
            c.H=p
            for f in ['pc.py','swap.py']:(p/f).write_bytes((prev/f).read_bytes())
            c.confirm(args,m,fit,val,ref,root,[6042,8042])
            self.assertEqual(c.read(root/'accuracy.json')['seeds'],[6042,8042])
            for file in p.glob('SWAP_SEND_*.zip'):
                with zipfile.ZipFile(file) as z:
                    self.assertIsNone(z.testzip());self.assertIn('audit.json',z.namelist())
                    self.assertFalse(any(k.endswith('.pt') or 'predictions.jsonl' in k for k in z.namelist()))
        finally:c.H=prev
if __name__=='__main__':unittest.main(verbosity=2)

