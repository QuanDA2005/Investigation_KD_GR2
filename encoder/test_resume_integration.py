"""Tiny-architecture integration test only, never a research result."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer,RobertaConfig,RobertaForSequenceClassification
from artifact_contract import file_digest
import experiment

ROOT=Path(__file__).resolve().parent


class ResumeIntegration(unittest.TestCase):
    def test_checkpoint_restart_equals_uninterrupted_weights(self):
        token_source=ROOT/'models/nli-roberta-base'
        available=lambda path:(path/'tokenizer.json').exists() or ((path/'vocab.json').exists() and (path/'merges.txt').exists())
        if not available(token_source):token_source=ROOT/'models/roberta-base'
        if not available(token_source):self.skipTest('Download public tokenizer assets before integration test')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base=Path(tmp);assert base.resolve().is_relative_to(ROOT)
            source=base/'source';source.mkdir();data=base/'data';data.mkdir()
            torch.manual_seed(1)
            config=RobertaConfig(vocab_size=50265,hidden_size=12,num_hidden_layers=2,num_attention_heads=3,
                intermediate_size=24,max_position_embeddings=514,num_labels=3,
                id2label={0:'contradiction',1:'entailment',2:'neutral'})
            model=RobertaForSequenceClassification(config);model.save_pretrained(source)
            AutoTokenizer.from_pretrained(token_source,local_files_only=True).save_pretrained(source)
            rows=[dict(id=str(i),premise='A person is walking.',hypothesis='Someone is moving.',label=i%3,genre='unit-test',split='fit') for i in range(4)]
            (data/'fit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            def train(out,steps,resume=False):
                argv=['experiment.py','train','--model',str(source),'--data-dir',str(data),'--output',str(out),
                    '--steps',str(steps),'--batch','2','--accum','1','--max-length','16','--seed','999',
                    '--checkpoint-every','1','--save-model','--threads','1']
                if resume:argv+=['--resume']
                with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):experiment.main()
            one=base/'one';whole=base/'whole';interrupted=base/'interrupted'
            train(one,1);interrupted.mkdir()
            for name in ['resume.pt','run.json','selected_ids.json','training.jsonl']:shutil.copyfile(one/name,interrupted/name)
            train(whole,2);train(interrupted,2,True)
            self.assertEqual(file_digest(whole/'model/model.safetensors'),file_digest(interrupted/'model/model.safetensors'))
            result=json.loads((interrupted/'result.json').read_text())
            self.assertEqual(result['resumed_from_step'],1)
            self.assertGreater(result['encoder_probe_gradient_norm'],0)
            self.assertGreater(result['encoder_probe_weight_delta_l2'],0)
            self.assertEqual(result['training_tokens_total'],json.loads((whole/'result.json').read_text())['training_tokens_total'])
            self.assertEqual([json.loads(line)['step'] for line in (interrupted/'training.jsonl').read_text().splitlines()],[1,2])


if __name__=='__main__':unittest.main()
