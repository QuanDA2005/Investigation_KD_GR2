"""CPU sanity checks for loss, positive masks, reliability gate, gradient projection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
import torch.nn.functional as F
from evidence_kd_utils import (reliable_weights,weighted_kd_kl,
    known_other_positive_mask,one_sided_projection)


def test_selective_gate_rejects_wrong_teacher():
    teacher=torch.tensor([[5.,0.,1.],[0.,4.,2.],[5.,1.,3.]])
    gold=torch.arange(3)
    w,m=reliable_weights(teacher,gold,'selective',2.)
    assert torch.allclose(w,torch.tensor([1.,1.,0.]))
    assert m[2]<0


def test_weighted_kl_zero_when_student_equals_teacher():
    logits=torch.tensor([[1.,2.,3.],[2.,4.,0.]],requires_grad=True)
    loss=weighted_kd_kl(logits,logits.detach(),torch.ones(2))
    assert abs(float(loss.detach()))<1e-6
    loss.backward()
    assert logits.grad is not None


def test_zero_gate_zero_kd_gradient():
    logits=torch.randn(3,5,requires_grad=True)
    loss=weighted_kd_kl(logits,logits.detach()+.5,torch.zeros(3))
    loss.backward()
    assert float(loss.detach())==0
    assert logits.grad.abs().sum().item()==0


def test_known_positive_mask():
    qids=['q1','q2']
    docs=['a','b','c']
    qrels={'q1':{'a','b'},'q2':{'b'}}
    m=known_other_positive_mask(qids,docs,qrels,'cpu')
    assert m.tolist()==[[False,True,False],[False,False,False]]


def test_projection_protects_supervised_gradient():
    gs=[torch.tensor([1.,0.]),torch.tensor([1.])]
    gk=[torch.tensor([-2.,2.]),torch.tensor([-1.])]
    combined,stats=one_sided_projection(gs,gk)
    projected=[tot-sup for tot,sup in zip(combined,gs)]
    dot=sum(float((a*b).sum()) for a,b in zip(projected,gs))
    assert abs(dot)<1e-5
    assert stats['projection_applied']
    assert stats['cosine']<0


def test_train_toy_one_step():
    torch.manual_seed(1)
    model=torch.nn.Linear(4,3)
    x=torch.randn(3,4)
    y=torch.arange(3)
    teacher=torch.randn(3,3)
    opt=torch.optim.SGD(model.parameters(),lr=.1)
    before=model.weight.detach().clone()
    student=model(x)
    sup=F.cross_entropy(student,y)
    kd=weighted_kd_kl(student,teacher,torch.ones(3))
    params=list(model.parameters())
    gs=torch.autograd.grad(sup,params,retain_graph=True)
    gk=torch.autograd.grad(.5*kd,params)
    combined,_=one_sided_projection(gs,gk)
    for p,g in zip(params,combined):p.grad=g
    opt.step()
    assert not torch.equal(before,model.weight.detach())


def test_trainer_end_to_end_with_synthetic_encoder(tmp_path,monkeypatch):
    """Exercise file/cache, pair sampling, both gradients, save on a FAKE encoder.

    Not a model-quality experiment and does not use any real pretrained model.
    """
    import importlib.util, json, hashlib, types, sys
    import numpy as np
    from unittest.mock import patch

    class DummySentenceTransformer(torch.nn.Module):
        def __init__(self,name,device='cpu'):
            super().__init__()
            self.emb=torch.nn.Embedding(128,8)
            self.to(device)
        def tokenize(self,texts):
            # one token per character here solely to exercise the training loop
            ids=[[ord(ch)%128 for ch in text[:32]] or [0] for text in texts]
            width=max(len(i) for i in ids)
            return {'input_ids':torch.tensor([r+[0]*(width-len(r)) for r in ids]),
                    'attention_mask':torch.tensor([[1]*len(r)+[0]*(width-len(r)) for r in ids])}
        def forward(self,toks):
            em=self.emb(toks['input_ids'])
            att=toks['attention_mask'].unsqueeze(-1)
            return {'sentence_embedding':(em*att).sum(dim=1)/att.sum(dim=1)}
        def save(self,path):
            path=Path(path);path.mkdir(parents=True,exist_ok=True)
            (path/'modules.json').write_text('[]',encoding='utf8')

    fake=types.ModuleType('sentence_transformers')
    fake.SentenceTransformer=DummySentenceTransformer
    monkeypatch.setitem(sys.modules,'sentence_transformers',fake)
    common_fake=types.ModuleType('common')
    def fake_save_json(path,obj):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj,default=str),encoding='utf8')
    common_fake.save_json=fake_save_json
    common_fake.load_scifact=lambda *args,**kwargs: (None,None,None)
    common_fake.seed_everything=lambda seed:torch.manual_seed(seed)
    monkeypatch.setitem(sys.modules,'common',common_fake)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    spec=importlib.util.spec_from_file_location('testable_train_evidence_kd',
              Path(__file__).resolve().parents[1]/'scripts'/'17_train_evidence_kd.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    docs={str(i):'document '+str(i) for i in range(12)}
    queries={f'q{i}':f'query {i}' for i in range(4)}
    qrels={f'q{i}':{str(i)} for i in range(4)}
    digest=hashlib.sha256('\n'.join(f'{d}:{docs[d]}' for d in sorted(docs)).encode()).hexdigest()[:16]
    mines={'meta':{'student':'fake-student','teacher':'fake-teacher','corpus_digest':digest,
                    'data_split':'SciFact train-fit SHA256'},
           'negatives':{qid:[str(i) for i in range(4,12)] for qid in queries}}
    neg_path=tmp_path/'mined.json';neg_path.write_text(json.dumps(mines))
    cache_path=tmp_path/'teacher.npz'
    np.random.seed(7)
    dq=np.random.randn(12,8).astype('float32');qq=np.random.randn(4,8).astype('float32')
    dq/=np.linalg.norm(dq,axis=1,keepdims=True);qq/=np.linalg.norm(qq,axis=1,keepdims=True)
    np.savez(cache_path,teacher=np.array('fake-teacher'),corpus_digest=np.array(digest),
             query_ids=np.array(sorted(queries)),doc_ids=np.array(sorted(docs)),
             query_vectors=qq,doc_vectors=dq)
    out=tmp_path/'run'
    argv=['runner','--method','selective_conflict','--student','fake-student',
          '--teacher','fake-teacher','--negatives',str(neg_path),
          '--teacher-cache',str(cache_path),'--out',str(out),
          '--steps','2','--batch','2','--device','cpu','--print-every','1']
    with patch.object(m,'load_scifact',return_value=(docs,queries,qrels)),patch.object(sys,'argv',argv):
        m.main()
    logs=json.loads((out/'train_log.json').read_text())
    assert len(logs)==2
    assert (out/'student'/'modules.json').exists()
    assert logs[0]['teacher_positive_top1_rate'] is not None
