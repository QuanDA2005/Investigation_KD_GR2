"""CPU plumbing test only. Random tiny 12-block model and synthetic labels."""
import pc, tempfile, torch, numpy as np, zipfile
from unittest.mock import patch
from transformers import RobertaConfig,RobertaForSequenceClassification
from pathlib import Path
r=pc.r
def tiny(*unused,**kwargs):
    cfg=RobertaConfig(num_hidden_layers=12,num_attention_heads=2,hidden_size=8,intermediate_size=16,vocab_size=32,num_labels=3,max_position_embeddings=32)
    return RobertaForSequenceClassification(cfg),None,[0,1,2],None
def tokens(tok,rows,*unused,**kwargs):
    ids=torch.tensor([[0,5+x['label'],7,2] for x in rows])
    return dict(input_ids=ids,attention_mask=torch.ones_like(ids))
def row(i):return dict(id=str(i),premise='p'+str(i),hypothesis='h',label=i%3,genre='x')
def test():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=pc.H) as tmp,patch.object(r,'load_model',tiny),patch.object(r,'tokenize',tokens),patch.dict(r.predict.__globals__,tokenize=tokens):
        root=Path(tmp);out=root/'out';out.mkdir()
        r.atomic_json(out/'plan.json',dict(smoke=True))
        args=r.parse_args(['--project',tmp,'--device','cpu','--budgets','1','2','--batch','2','--accum','1'])
        fit,val=list(map(row,range(9))),list(map(row,range(9,15)))
        r.validate_splits(fit,val)
        m,t,o,_=tiny()
        ref=r.score_model(m,t,o,val,args,out/'reference')
        z=np.eye(3,dtype=np.float32)[[x['label'] for x in fit]]
        z[0]=z[1]
        runs={}
        for depth,obj in pc.ARMS:
            key=f'{depth}_{obj}'
            dest=out/f'{key}_s42'
            conf=(args,root,fit,val,ref,np.ones(9),None if obj=='ce' else z,list(range(depth)),'full',obj,42,dest)
            r.train_run(*conf)
            runs[key]=pc.report(dest,ref,2)
            before=r.file_digest(dest/'complete.json')
            r.train_run(*conf)
            assert r.file_digest(dest/'complete.json')==before
        assert runs['6_ce']['params']<runs['8_ce']['params']<runs['12_ce']['params']
        assert len({v['params'] for v in runs.values()})==3
        pc.send(out,{42:dict(runs=runs,interaction_pp=pc.interaction(runs))})
        with zipfile.ZipFile(next(root.glob('COMPAT_SEND*.zip'))) as a:
            assert sum(x.endswith('/predictions.jsonl') for x in a.namelist())==21
            assert not any(x.endswith('.pt') for x in a.namelist())
        print('PASS CPU synthetic 7 arms x 2 steps; repeat completed runs, parameter counts, summary, ZIP')
if __name__=='__main__':test()
