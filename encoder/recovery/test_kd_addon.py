import tempfile,json,zipfile
from pathlib import Path
import GR2_KD as k
import run_study as r
from transformers import RobertaConfig,RobertaForSequenceClassification,PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import numpy as np

def main():
    r.torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=k.ROOT) as tmp:
        root=Path(tmp)
        a=r.parse_args(['--project',tmp,'--device','cpu','--batch','2','--accum','1','--max-length','12','--budgets','1','2'])
        src=root/'studies'/a.source_study
        (src/'data').mkdir(parents=True)
        model=src/'warmup_full'/'model'
        d=root/'runs'/a.study
        cfg=RobertaConfig(vocab_size=16,hidden_size=12,num_hidden_layers=12,num_attention_heads=3,intermediate_size=18,max_position_embeddings=64,num_labels=3,id2label={0:'contradiction',1:'entailment',2:'neutral'})
        r.seed_all(123)
        m=RobertaForSequenceClassification(cfg)
        m.save_pretrained(model)
        backend=Tokenizer(WordLevel({'<unk>':0,'<pad>':1,'a':2,'b':3},unk_token='<unk>'))
        backend.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='<unk>',pad_token='<pad>')
        tok.save_pretrained(model)
        fit=[dict(id=str(i),premise='a',hypothesis='b',label=i%3,genre='x',split='fit') for i in range(6)]
        val=[dict(row,id='s'+row['id'],premise='b',split='selector_val') for row in fit]
        for rows in (fit,val):
            (src/'data'/(rows[0]['split']+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
        ref=r.score_model(m,tok,[0,1,2],val,a,d/'reference')
        r.atomic_json(d/'INPUTS.json',dict(source=r.model_digest(model),fit=r.rows_digest(fit),selector=r.rows_digest(val),length=12))
        try:k.run(a,d,'check')
        except ValueError as e:assert 'Finish Controls' in str(e)
        else:raise AssertionError('Accepted missing CE')
        masks=dict(r.candidate_masks(),full12=list(range(12)))
        for s in k.SEEDS:
            for n in ('full12',*k.CUTS):
                r.train_run(a,model,fit,val,ref,np.ones(len(fit),dtype=np.float32),None,masks[n],'full','ce',s,d/k.key(n,'ce',s))
        before={p:r.file_digest(p) for p in d.rglob('*') if p.is_file()}
        k.run(a,d,'check')
        def summary(p):
            with zipfile.ZipFile(p) as z:
                assert not any(t.endswith(('.pt','.npz')) for t in z.namelist())
                return json.loads(z.read('KD_SUMMARY.json'))
        pilot=summary(k.run(a,d,'pilot'))
        assert pilot['complete_paired_seeds']==[42] and len(pilot['records'])==13
        first={p:p.stat().st_mtime_ns for p in d.glob('*kd*/complete.json')}
        full=summary(k.run(a,d,'all'))
        assert full['complete_paired_seeds']==list(k.SEEDS) and len(full['records'])==21 and not full['missing']
        assert summary(k.run(a,d,'export'))==full
        assert all(p.stat().st_mtime_ns==t for p,t in first.items())
        assert all(r.file_digest(p)==t for p,t in before.items())
        assert abs(full['teacher_gate']['active_fraction']-1/3)<1e-7
        with (d/'teacher_fit.npz').open('ab') as f:f.write(b'bad')
        try:k.run(a,d,'all')
        except ValueError as e:assert 'Teacher cache mismatch' in str(e)
        else:raise AssertionError('Bad teacher digest accepted')
        print('PASS: CPU tiny RoBERTa CE 9, KD pilot 4, all 12, resume/skip, gate, ZIP, CE preservation, missing CE and bad cache rejection.')
if __name__=='__main__':main()
