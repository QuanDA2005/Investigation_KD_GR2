import importlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification


class RunnerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_analyzer_requires_complete_panel_then_emits_selection(self):
        import subprocess
        import sys
        from study_core import candidate_masks
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root=Path(folder)
            rows=[dict(id=str(i),label=i%3,prediction=i%3,premise_group=str(i),tokens=20,genre='x') for i in range(6)]
            payload=''.join(json.dumps(r)+'\n' for r in rows)
            (root/'reference').mkdir()
            (root/'reference'/'predictions.jsonl').write_text(payload)
            command=[sys.executable,str(Path(__file__).parent/'analyze_study.py'),'--study',str(root),
                     '--require-complete-search','--min-group','1']
            incomplete=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(incomplete.returncode,0)
            self.assertIn('Incomplete search panel',incomplete.stderr)
            for name,keep in candidate_masks().items():
                for seed in [42,73,101]:
                    run=root/f'{name}_full_ce_s{seed}'
                    run.mkdir()
                    (run/'contract.json').write_text(json.dumps(dict(seed=seed,keep=keep,scope='full',objective='ce')))
                    for step in [0,100,1000]:
                        target=run/f'step_{step}'
                        target.mkdir()
                        (target/'predictions.jsonl').write_text(payload)
            complete=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(complete.returncode,0,complete.stderr)
            result=json.loads((root/'ANALYSIS.json').read_text())
            self.assertTrue(all(r['candidate_count']==8 and r['winner'] is not None for r in result['aggregated_selection']))

    def test_uncommitted_log_tail_is_archived_before_replay(self):
        runner=importlib.import_module('run_study')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path=Path(folder)/'training.jsonl'
            path.write_text('{"step":1}\n{"step":2}\n{"step":',encoding='utf-8')
            runner.rewind_training_log(path,1)
            self.assertEqual(path.read_text(),'{"step": 1}\n')
            self.assertEqual(len(list(Path(folder).glob('abandoned_attempt*'))),1)

    def test_partial_prediction_payload_is_not_treated_as_completed(self):
        runner=importlib.import_module('run_study')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path=Path(folder)
            (path/'predictions.jsonl').write_text('{"id":')
            self.assertIsNone(runner.complete_predictions(path))

    def test_loss_overflow_retries_same_step_after_scale_reduction(self):
        runner=importlib.import_module('run_study')
        from types import SimpleNamespace
        from transformers import BatchEncoding
        class TinyClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear=torch.nn.Linear(2,3)
            def forward(self,input_ids,attention_mask):
                return SimpleNamespace(logits=self.linear(input_ids.float()))
        model=TinyClassifier()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        scaler=torch.amp.GradScaler('cpu',init_scale=2.)
        calls=[]
        def inject_one_overflow(gradient):
            calls.append(1)
            return gradient*float('inf') if len(calls)==1 else gradient
        model.linear.weight.register_hook(inject_one_overflow)
        def tokenizer(first,second,**kwargs):
            return BatchEncoding(dict(input_ids=torch.ones(len(first),2,dtype=torch.long),
                                      attention_mask=torch.ones(len(first),2,dtype=torch.long)))
        rows=[dict(premise='a',hypothesis='b') for _ in range(2)]
        args=runner.parse_args(['--project','.','--device','cpu','--batch','2','--accum','1'])
        before=model.linear.weight.detach().clone()
        _,gradient,tokens,retries=runner.optimizer_update(model,tokenizer,[0,1,2],rows,np.array([0,1]),
            np.ones(2,dtype=np.float32),None,optimizer,scaler,args,42,0,'full','ce')
        self.assertEqual(retries,1)
        self.assertEqual(tokens,4)
        self.assertTrue(np.isfinite(gradient))
        self.assertFalse(torch.equal(before,model.linear.weight))
    def test_custom_mask_and_head_training_preserve_backbone(self):
        runner = importlib.import_module('run_study')
        model = RobertaForSequenceClassification(RobertaConfig(vocab_size=32, hidden_size=12,
                num_hidden_layers=12, num_attention_heads=3, intermediate_size=18,
                max_position_embeddings=32, num_labels=3))
        original = model.roberta.encoder.layer[11]
        runner.apply_mask(model, [0, 2, 3, 5, 6, 8, 9, 11], 'head')
        self.assertEqual(len(model.roberta.encoder.layer), 8)
        self.assertIs(model.roberta.encoder.layer[-1], original)
        before = model.roberta.embeddings.word_embeddings.weight.detach().clone()
        head = model.classifier.out_proj.weight.detach().clone()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        torch.nn.functional.cross_entropy(model(input_ids=torch.tensor([[0, 4, 5, 2]])).logits,
                                         torch.tensor([1])).backward()
        optimizer.step()
        self.assertTrue(torch.equal(before, model.roberta.embeddings.word_embeddings.weight))
        self.assertFalse(torch.equal(head, model.classifier.out_proj.weight))

    def test_resume_replays_same_weights_and_predictions(self):
        runner = importlib.import_module('run_study')
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            config = RobertaConfig(vocab_size=16, hidden_size=12, num_hidden_layers=12,
                num_attention_heads=3, intermediate_size=18, max_position_embeddings=64,
                num_labels=3, id2label={0:'contradiction',1:'entailment',2:'neutral'})
            model = RobertaForSequenceClassification(config)
            model.save_pretrained(root/'model')
            backend = Tokenizer(WordLevel({'<unk>':0,'<pad>':1,'a':2,'b':3}, unk_token='<unk>'))
            backend.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>',pad_token='<pad>').save_pretrained(root/'model')
            fit = [dict(id=str(i), premise='a', hypothesis='b', label=i%3, genre='x',split='fit') for i in range(6)]
            selector = [dict(r,id='s'+r['id'],premise='b',split='selector_val') for r in fit]
            args = runner.parse_args(['--project',str(root),'--device','cpu','--batch','2','--accum','1',
                                      '--max-length','12','--budgets','1','2','--seeds','42','--keep-milestone-state'])
            reference = runner.score_model(model, PreTrainedTokenizerFast.from_pretrained(root/'model'), [0,1,2],selector,args,root/'reference')
            weights = np.ones(6,dtype=np.float32)
            runner.train_run(args,root/'model',fit,selector,reference,weights,None,list(range(8)),'full','ce',42,root/'direct')
            saved = torch.load(root/'direct'/'resume.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['step'],2)
            # Resume from a completed step-1 checkpoint, continuing the same schedule.
            (root/'resumed').mkdir()
            first = torch.load(root/'direct'/'step_1.pt',map_location='cpu',weights_only=False)
            torch.save(first,root/'resumed'/'resume.pt')
            runner.train_run(args,root/'model',fit,selector,reference,weights,None,list(range(8)),'full','ce',42,root/'resumed')
            second = torch.load(root/'resumed'/'resume.pt',map_location='cpu',weights_only=False)
            self.assertTrue(all(torch.equal(saved['model'][k],second['model'][k]) for k in saved['model']))
            self.assertEqual(json.loads((root/'direct'/'step_2'/'paired.json').read_text()),
                             json.loads((root/'resumed'/'step_2'/'paired.json').read_text()))


if __name__ == '__main__':
    unittest.main()
