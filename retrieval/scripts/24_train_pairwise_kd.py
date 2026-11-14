"""Matched controlled extension of 17_train_evidence_kd.py.

Uses same SciFact fit split, candidate-set construction, CE, optimizer, teacher
cache, temp, LR and steps, but tests a *different KD signal* (soft teacher
pairwise preferences) against listwise KL. NOT a new research method.
Run after scripts/16_mine_hard_negatives.py; output is independent.
"""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from common import load_scifact,save_json,seed_everything
from evidence_kd_utils import reliable_weights,known_other_positive_mask,gradients_info
from pairwise_kd_utils import pairwise_teacher_loss


def load_original_helpers():
    source=Path(__file__).with_name('17_train_evidence_kd.py')
    if not source.is_file():raise FileNotFoundError(f'Missing earlier addon {source}; extract BOTH ZIPs to project root')
    spec=importlib.util.spec_from_file_location('gr2_evidence_training_helpers',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=['pairwise_kd','selective_pairwise'])
    p.add_argument('--student',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--teacher',default='sentence-transformers/all-mpnet-base-v2')
    p.add_argument('--data',default='data')
    p.add_argument('--negatives',default='results/next_round/hard_negatives_fit.json')
    p.add_argument('--teacher-cache',default='results/next_round/teacher_fit.npz')
    p.add_argument('--out',default=None)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--neg-per-query',type=int,default=1)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--temperature',type=float,default=.1)
    p.add_argument('--kd-weight',type=float,default=.5)
    p.add_argument('--gate-scale',type=float,default=2.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--probe-every',type=int,default=20)
    p.add_argument('--print-every',type=int,default=20)
    a=p.parse_args()
    if a.steps<1 or a.batch<2 or a.neg_per_query<1 or a.lr<=0 or a.temperature<=0 or a.kd_weight<0 or a.gate_scale<=0:
        p.error('Invalid training parameters')
    seed_everything(a.seed)
    helper=load_original_helpers()
    docs,queries,qrels=load_scifact(a.data,split='train',subset='fit',limit_queries=0)
    negative_map,digest=helper.read_precomputed(a,docs,queries)
    q_index,d_index,tq,td=helper.load_teacher_cache(a.teacher_cache,a.teacher,digest,queries,docs,a.device)
    pairs=[(q,sorted(p)[0]) for q,p in sorted(qrels.items()) if p]
    if len(pairs)<a.batch:raise ValueError('Insufficient distinct positive pairs')
    model=SentenceTransformer(a.student,device=a.device)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr)
    params=[x for x in model.parameters() if x.requires_grad]
    if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    out=Path(a.out or f'results/extended/{a.method}_{a.steps}steps_seed{a.seed}')
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Output directory exists: {out}')
    out.mkdir(parents=True,exist_ok=True)
    logs=[];start=time.perf_counter()
    for step in range(1,a.steps+1):
        qids,docids,qtexts,dtexts=helper.prepare_batch(pairs,queries,docs,qrels,negative_map,a.batch,a.neg_per_query)
        sq=helper.encode_trainable(model,qtexts,a.device)
        sd=helper.encode_trainable(model,dtexts,a.device)
        logits=(sq@sd.T)/a.temperature
        positives=torch.arange(a.batch,device=a.device)
        mask=known_other_positive_mask(qids,docids,qrels,a.device)
        logits=logits.masked_fill(mask,-1e4)
        supervised=F.cross_entropy(logits,positives)
        qi=torch.tensor([q_index[q] for q in qids],device=a.device)
        di=torch.tensor([d_index[d] for d in docids],device=a.device)
        with torch.no_grad():
            tlogits=(tq.index_select(0,qi)@td.index_select(0,di).T)/a.temperature
            tlogits=tlogits.masked_fill(mask,-1e4)
            mode='selective' if a.method=='selective_pairwise' else 'full'
            weights,margins=reliable_weights(tlogits,positives,mode,a.gate_scale)
        kd=pairwise_teacher_loss(logits,tlogits,positives,weights,mask)
        loss=supervised+a.kd_weight*kd
        if not bool(torch.isfinite(loss)):raise FloatingPointError(f'Nonfinite loss step {step}')
        optimizer.zero_grad(set_to_none=True)
        diagnostic={}
        if a.probe_every>0 and step%a.probe_every==0:
            gs=torch.autograd.grad(supervised,params,retain_graph=True,allow_unused=True)
            gk=torch.autograd.grad(a.kd_weight*kd,params,retain_graph=True,allow_unused=True)
            diagnostic=gradients_info(gs,gk)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
        row={'step':step,'supervised_ce':float(supervised.detach()),'pairwise_teacher_bce':float(kd.detach()),
             'total_loss':float(loss.detach()),'grad_norm_preclip':float(norm.detach()),
             'teacher_positive_top1_rate':float((margins>0).float().mean()),
             'active_kd_fraction':float((weights>0).float().mean()),
             'mean_kd_weight':float(weights.mean()),**diagnostic}
        logs.append(row)
        if step==1 or step%a.print_every==0:print(json.dumps(row,ensure_ascii=False),flush=True)
    model.save(str(out/'student'))
    save_json(out/'run.json',{**vars(a),'student_checkpoint':str(out/'student'),
        'negative_corpus_digest':digest,'train_split':'SciFact train-fit SHA256 only',
        'training_seconds_excluding_cache':time.perf_counter()-start,
        'gpu_peak_memory_allocated_bytes':int(torch.cuda.max_memory_allocated()) if a.device.startswith('cuda') else None,
        'warning':'Pairwise teacher preferences are a baseline; no novelty claim. Compare to matched SFT and KL on same pool.'})
    save_json(out/'train_log.json',logs)
    print('Saved:',out/'student')

if __name__=='__main__':main()
