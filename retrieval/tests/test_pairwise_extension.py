"""CPU tests: math + safe split/negative logic + aggregation + report missing flags.

Tests do NOT train pretrained MPNet/MiniLM. They validate only primitives and
safety checks. Run with pytest from project root after addon extraction.
"""
import importlib.util
import json
import sys
from pathlib import Path
import pytest
import torch

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from pairwise_kd_utils import pairwise_teacher_loss


def load_script(filename):
    path=SCRIPTS/filename
    spec=importlib.util.spec_from_file_location(filename.replace('.py','').replace('-','_'),path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pairwise_student_follows_teacher_preference():
    teacher=torch.tensor([[2.0,0.,-1.]])
    positive=torch.tensor([0]);weights=torch.ones(1)
    good=torch.tensor([[2.,0.,-1.]],requires_grad=True)
    bad=torch.tensor([[-2.,0.,1.]],requires_grad=True)
    lgood=pairwise_teacher_loss(good,teacher,positive,weights)
    lbad=pairwise_teacher_loss(bad,teacher,positive,weights)
    assert lgood.item()<lbad.item()
    lgood.backward()
    assert torch.isfinite(good.grad).all()
    assert good.grad.abs().max().item()<1e-5  # target matches student logits


def test_pairwise_excludes_known_other_positive():
    student=torch.tensor([[0.5,2.0,-1.0]],requires_grad=True)
    teacher=torch.tensor([[1.0,1.5,-1.5]])
    forbidden=torch.tensor([[False,True,False]])
    loss=pairwise_teacher_loss(student,teacher,torch.tensor([0]),torch.ones(1),forbidden)
    loss.backward()
    assert student.grad[0,1].item()==pytest.approx(0.0,abs=1e-8)
    assert student.grad[0,2].abs().item()>0


def test_pairwise_zero_gate_still_differentiable():
    s=torch.tensor([[0.5,0.3]],requires_grad=True)
    loss=pairwise_teacher_loss(s,torch.tensor([[1.,0.]]),torch.tensor([0]),torch.zeros(1))
    assert loss.item()==pytest.approx(0)
    loss.backward()
    assert s.grad.abs().sum().item()==pytest.approx(0)


def test_pairwise_shape_guard():
    with pytest.raises(ValueError):
        pairwise_teacher_loss(torch.randn(2,3),torch.randn(2,4),torch.tensor([0,1]),torch.ones(2))


def test_random_pool_no_known_positive_and_deterministic():
    mine=load_script('23_mine_alternative_negatives.py')
    docs={str(i):'some corpus text' for i in range(30)}
    queries={'q1':'hello','q2':'world'}
    qrels={'q1':{'1','2'},'q2':{'3'}}
    a=mine.make_pool(docs,queries,qrels,'random',6,42)
    b=mine.make_pool(docs,queries,qrels,'random',6,42)
    assert a==b
    assert all(len(v)==len(set(v))==6 for v in a.values())
    assert all(not (set(v)&qrels[q]) for q,v in a.items())


def test_teacher_student_audit_synthetic():
    m=load_script('20_teacher_student_audit.py')
    rows={m.TEACHER:[{'query_id':'q','top10':['d','x'],'positive_ids':['d'],'ndcg10':1.}],
          m.STUDENT:[{'query_id':'q','top10':['x','d'],'positive_ids':['d'],'ndcg10':.63093}]}
    out=m.audit(rows,{'q':'this is a test'},{'q':{'d'}})
    assert out[0]['group']=='teacher_better'
    assert out[0]['teacher_first_relevant_rank_at10']==1
    assert out[0]['student_first_relevant_rank_at10']==2
    rows[m.STUDENT][0]['positive_ids']=['x']
    with pytest.raises(ValueError):m.audit(rows,{'q':'this is a test'},{'q':{'d'}})


def test_multiseed_aggregate_validates_matched_configs(tmp_path):
    m=load_script('26_multiseed_summary.py')
    files=[]
    for seed,delta in [(42,.02),(43,-.01)]:
        obj={'matched_config':{'seed':seed,'steps':100,'batch':8},
             'models':{'sft_hard':{},'kl_hard':{}},
             'per_group':[{'method':'kl_hard','group':'all','n_queries':169,
                           'delta_ndcg10_vs_matched_sft':delta}]}
        path=tmp_path/f'{seed}.json';path.write_text(json.dumps(obj));files.append(path)
    result=m.aggregate(files)
    assert result['n_seeds']==2
    assert result['methods']['kl_hard']['mean_delta_ndcg10']==pytest.approx(.005)
    with pytest.raises(ValueError):m.aggregate([files[0],files[0]])


def test_progress_report_never_fabricates_missing_runs(tmp_path):
    m=load_script('27_build_progress_report.py')
    txt=m.build(tmp_path)
    assert 'Chưa chạy' in txt
    assert 'không' in txt.lower()


def test_negative_pool_policy_comparison_requires_matching_training(tmp_path):
    mod=load_script('29_compare_negative_policies.py')
    paths={}
    for name,ndcg,step in [('dense',.7,100),('random',.6,100),('bad_steps',.6,50)]:
        run=tmp_path/name
        (run/'student').mkdir(parents=True)
        meta={'method':'sft_hard','seed':42,'steps':step,'batch':8,'neg_per_query':1,
              'lr':2e-5,'temperature':.1,'student':'minilm','negatives':name}
        (run/'run.json').write_text(json.dumps(meta),encoding='utf8')
        model=str(run/'student')
        evalfile=tmp_path/f'eval_{name}.json'
        evalfile.write_text(json.dumps([{'model':model,'split':'train','subset':'dev',
               'n_queries':169,'ndcg@10':ndcg}]),encoding='utf8')
        errors={model:[{'query_id':str(i),'positive_ids':['d'],'ndcg10':ndcg}
                       for i in range(169)]}
        (tmp_path/f'eval_{name}_error_cases.json').write_text(json.dumps(errors),encoding='utf8')
        paths[name]=str(evalfile)
    out=mod.compare({'dense':paths['dense'],'random':paths['random']})
    assert out['comparison'][1]['delta_vs_dense']==pytest.approx(-.1)
    with pytest.raises(ValueError):
        mod.compare({'dense':paths['dense'],'bad':paths['bad_steps']})
