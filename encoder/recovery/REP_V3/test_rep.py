import tempfile, unittest
from unittest.mock import patch
from pathlib import Path
import run_rep as u
from run_rep import r,torch,np
from transformers import RobertaConfig,RobertaForSequenceClassification,PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

class Test(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(u.auc([0,1],[1,1]),.5)
        self.assertEqual(u.auc([0,1],[1,2]),1)
        self.assertIsNone(u.auc([1],[2]))
    def test_geometry(self):
        x=torch.randn(100,16)
        y=2*x.flip(1)+3
        v=u.alignment(x,y,u.gram(x),u.gram(y),torch.randperm(len(x)))
        self.assertAlmostEqual(v['cka'],1,places=5)
        self.assertLess(v['null_cka'],.6)
        self.assertLess(v['centered_cosine'],.7)
        with self.assertRaises(ValueError):u.gram(x*0)

    def test_errors(self):
        a=[dict(id=str(i),logits=[.5,.3,.1],prediction=i%2,label=0,premise_group='g',tokens=4,genre='a') for i in range(80)]
        b=[dict(x,prediction=(i//2)%2) for i,x in enumerate(a)]
        v=u.errors(a,b,{'d':np.array([float(i%4==2) for i in range(80)])})
        self.assertEqual(v['matched_lost'],20)
        self.assertEqual(v['d_matched_delta'],1.)
        self.assertTrue(all(v[k]==20 for k in ('lost','fixed','both_wrong','kept')))
        with self.assertRaises(ValueError):u.errors(a,b[::-1],{})
        with self.assertRaises(ValueError):r.validate_splits([dict(a[0],premise='a')],[dict(a[1],premise=' A ')])

    def test_end_to_end(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(dir=u.ROOT) as d:
            root=Path(d);path=root/'model';folder=root/'head'
            model=RobertaForSequenceClassification(RobertaConfig(vocab_size=16,hidden_size=12,
                num_hidden_layers=12,num_attention_heads=3,intermediate_size=18,max_position_embeddings=64,
                num_labels=3,id2label={0:'contradiction',1:'entailment',2:'neutral'}))
            model.save_pretrained(path)
            backend=Tokenizer(WordLevel({'<unk>':0,'<pad>':1,'a':2,'b':3},unk_token='<unk>'))
            backend.pre_tokenizer=Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',pad_token='<pad>').save_pretrained(path)
            fit=[dict(id=str(i),premise='a',hypothesis='b',label=i%3,genre='x',split='fit') for i in range(8)]
            val=[dict(x,id='s'+x['id'],premise='b' if i%2 else 'a b',split='selector_val') for i,x in enumerate(fit)]
            args=r.parse_args(['--project',d,'--device','cpu','--batch','2','--accum','1','--max-length','12','--budgets','1','2'])
            model,tok,order,_=r.load_model(path,0,'suffix','cpu')
            ref=r.score_model(model,tok,order,val,args,root/'ref')
            x,_=u.extract(model,tok,order,val,ref,args)
            keep=u.MASKS['suffix']
            r.train_run(args,path,fit,val,ref,np.ones(len(fit),dtype=np.float32),None,keep,'head','ce',42,folder)
            r.apply_mask(model,keep,'head')
            with self.assertRaises(ValueError):u.checkpoint(model,folder,1,True)
            u.checkpoint(model,folder,2,True)
            pred=r.complete_predictions(folder/'step_2')
            y,_=u.extract(model,tok,order,val,pred,args)
            self.assertTrue(torch.allclose(x[7],y[-1]))
            v=u.analyze(x,y,keep,ref,pred)
            self.assertEqual(len(v['layers']),16)
            self.assertAlmostEqual(v['layers'][-2]['cka'],1.,places=5)
            with self.assertRaises(ValueError):u.extract(model,tok,order,val,pred[::-1],args)
            t=np.random.default_rng(1).normal(size=(len(fit),3)).astype('float32')
            r.train_run(args,path,fit,val,ref,np.ones(len(fit),dtype=np.float32),t,u.MASKS['even'],'full','gated_kd',42,root/'kd')
            model,_,_,_=r.load_model(path,0,'suffix','cpu')
            r.apply_mask(model,u.MASKS['even'],'full')
            u.checkpoint(model,root/'kd',2)
            u.extract(model,tok,order,val,r.complete_predictions(root/'kd'/'step_2'),args)
            alias='even_full_gated_kd_s42'
            (root/'kd').rename(root/alias)
            def read_predictions(rel):
                if rel.startswith('full12'):return ref
                run,step=rel.split('/')
                return r.complete_predictions(root/('head' if run.startswith('suffix') else alias)/
                    {'step_100':'step_1','step_1000':'step_2','step_0':'step_0'}[step])
            args.seeds=[42]
            validator=u.checkpoint
            with patch.object(u,'OLD',root),patch.object(u,'OUT',root/'out'),patch.object(u,'LOCK',{'contracts':[alias]}),patch.object(u,'cached',read_predictions),patch.object(u,'checkpoint',lambda m,f,n:validator(m,f,2)):
                u.representations(args,path,fit,val,ref)
                res=u.read(root/'out'/'analysis'/(alias+'.json'))
                self.assertIn('cut_pnka_auc',res['early'])
                self.assertEqual(res['vs_continued']['n'],8)
                for f in ('run_rep.py','v2_lock.json','audit_logits.py'):
                    (root/f).write_bytes((u.ROOT/f).read_bytes())
                with patch.object(u,'ROOT',root):
                    u.export()
                    with u.zipfile.ZipFile(next(root.glob('REP_SEND*.zip'))) as z:
                        self.assertIsNone(z.testzip())
                        self.assertIn('early.csv',z.namelist())
                        self.assertFalse(any(n.endswith('.pt') for n in z.namelist()))
if __name__=='__main__':unittest.main(verbosity=2)
