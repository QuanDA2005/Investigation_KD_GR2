"""SciFact hard-negative SFT/KD controls; PCGrad-inspired optional projection.

Experiment, NOT a claimed novel method and NOT TALAS/EMO reproduction.
Run from original GR2 project root after scripts/16_mine_hard_negatives.py.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from common import load_scifact, save_json, seed_everything
from evidence_kd_utils import (reliable_weights,weighted_kd_kl,
    known_other_positive_mask,gradients_info,one_sided_projection)


def encode_trainable(model, texts, device):
    toks=model.tokenize(texts)
    toks={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in toks.items()}
    return F.normalize(model(toks)['sentence_embedding'],dim=-1)


def prepare_batch(pairs, queries, docs, qrels, negative_map, batch_size, neg_per_query):
    chosen=[]; selected_q=set(); selected_docs=set()
    for _ in range(batch_size*200):
        q,d=random.choice(pairs)
        if q not in selected_q and d not in selected_docs:
            chosen.append((q,d));selected_q.add(q);selected_docs.add(d)
        if len(chosen)==batch_size:break
    if len(chosen)!=batch_size:
        raise RuntimeError('Could not sample distinct fit queries and positive docs')
    qids=[q for q,d in chosen]
    docids=[d for q,d in chosen]
    all_known_pos=set().union(*(qrels[q] for q in qids))
    negatives=[]
    for q,d in chosen:
        eligible=[candidate for candidate in negative_map[q]
                  if candidate not in selected_docs and candidate not in negatives
                  and candidate not in all_known_pos]
        if len(eligible)<neg_per_query:
            raise RuntimeError(f'Not enough allowed mined negatives for {q}; rerun mining with larger top-k')
        negatives.extend(random.sample(eligible[:min(len(eligible), max(neg_per_query,20))],neg_per_query))
    docids.extend(negatives)
    return qids,docids,[queries[q] for q in qids],[docs[d] for d in docids]


def read_precomputed(args, docs, queries):
    path=Path(args.negatives)
    obj=json.loads(path.read_text(encoding='utf8'))
    meta=obj['meta'];neg=obj['negatives']
    digest=hashlib.sha256('\n'.join(f'{d}:{docs[d]}' for d in sorted(docs)).encode('utf8')).hexdigest()[:16]
    if meta['student']!=args.student or meta['teacher']!=args.teacher or meta['corpus_digest']!=digest:
        raise ValueError('Negative mining cache does not match student/teacher/corpus. Remine first.')
    if meta['data_split']!='SciFact train-fit SHA256' or set(neg)!=set(queries):
        raise ValueError('Negative mining file must contain fit-only query IDs')
    for q,ds in neg.items():
        if any(d not in docs for d in ds):raise ValueError('Unknown doc id in negatives')
    return neg,digest


def load_teacher_cache(path, teacher_name, digest, queries, docs, device):
    with np.load(path,allow_pickle=False) as cache:
        if str(cache['teacher'])!=teacher_name or str(cache['corpus_digest'])!=digest:
            raise ValueError('Teacher cache model/corpus mismatch. Rerun mining.')
        qids=list(cache['query_ids'].astype(str)); docids=list(cache['doc_ids'].astype(str))
        if set(qids)!=set(queries) or set(docids)!=set(docs):
            raise ValueError('Teacher cache IDs mismatch fit data')
        qv=torch.from_numpy(cache['query_vectors'].copy()).to(device)
        dv=torch.from_numpy(cache['doc_vectors'].copy()).to(device)
    return {q:i for i,q in enumerate(qids)}, {d:i for i,d in enumerate(docids)}, qv, dv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=['sft_hard','kl_hard','selective_kl','conflict_kl','selective_conflict'])
    p.add_argument('--student',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--teacher',default='sentence-transformers/all-mpnet-base-v2')
    p.add_argument('--data',default='data')
    p.add_argument('--negatives',default='results/next_round/hard_negatives_fit.json')
    p.add_argument('--teacher-cache',default='results/next_round/teacher_fit.npz')
    p.add_argument('--out',default=None)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--neg-per-query',type=int,default=1)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--temperature',type=float,default=.1)
    p.add_argument('--kd-weight',type=float,default=.5)
    p.add_argument('--gate-scale',type=float,default=2.0,
                   help='Ramp teacher-positive margin / gate-scale to [0,1]')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--probe-every',type=int,default=0,help='Extra gradient diagnostics every N steps, 0=off')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--print-every',type=int,default=20)
    args=p.parse_args()
    if args.steps<1 or args.batch<2 or args.neg_per_query<0 or args.lr<=0 or args.temperature<=0 or args.kd_weight<0 or args.gate_scale<=0:
        p.error('Bad training parameters')
    seed_everything(args.seed)
    docs,queries,qrels=load_scifact(args.data,split='train',subset='fit',limit_queries=0)
    neg,digest=read_precomputed(args,docs,queries)
    pairs=[(q,sorted(rel)[0]) for q,rel in sorted(qrels.items()) if rel]
    if len(pairs)<args.batch:raise ValueError('Not enough positive pairs')
    kd_mode=None if args.method=='sft_hard' else ('selective' if args.method in ('selective_kl','selective_conflict') else 'full')
    project=args.method in ('conflict_kl','selective_conflict')
    q_index=d_index=tq=td=None
    if kd_mode is not None:
        q_index,d_index,tq,td=load_teacher_cache(args.teacher_cache,args.teacher,digest,queries,docs,args.device)
    model=SentenceTransformer(args.student,device=args.device)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    params=[p for p in model.parameters() if p.requires_grad]
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    out=Path(args.out or f'results/next_round/{args.method}_seed{args.seed}')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; choose a fresh --out to avoid overwriting old results')
    out.mkdir(parents=True,exist_ok=True)
    logs=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        qids,docids,qtexts,dtexts=prepare_batch(pairs,queries,docs,qrels,neg,args.batch,args.neg_per_query)
        sq=encode_trainable(model,qtexts,args.device)
        sd=encode_trainable(model,dtexts,args.device)
        logits=(sq@sd.T)/args.temperature
        positive=torch.arange(args.batch,device=args.device)
        mask=known_other_positive_mask(qids,docids,qrels,args.device)
        # Exclude other KNOWN positives instead of training false negatives against them.
        logits=logits.masked_fill(mask,-1e4)
        supervised=F.cross_entropy(logits,positive)
        kd=logits.sum()*0.0;diag={'teacher_positive_top1_rate':None,'active_kd_fraction':0.,'mean_kd_weight':0.}
        if kd_mode:
            qi=torch.tensor([q_index[q] for q in qids],device=args.device)
            di=torch.tensor([d_index[d] for d in docids],device=args.device)
            with torch.no_grad():
                teacher_logits=(tq.index_select(0,qi)@td.index_select(0,di).T)/args.temperature
                teacher_logits=teacher_logits.masked_fill(mask,-1e4)
                weights,margins=reliable_weights(teacher_logits,positive,kd_mode,args.gate_scale)
            kd=weighted_kd_kl(logits,teacher_logits,weights)
            diag={
                'teacher_positive_top1_rate':float((margins>0).float().mean().item()),
                'active_kd_fraction':float((weights>0).float().mean().item()),
                'mean_kd_weight':float(weights.mean().item()),
                'teacher_margin_mean':float(margins.mean().item()),
                'student_positive_top1_rate':float((logits.argmax(dim=1)==positive).float().mean().item())
            }
        total=supervised+args.kd_weight*kd
        if not torch.isfinite(total).item():raise FloatingPointError(f'Nonfinite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        info={}
        should_probe=bool(kd_mode and (project or (args.probe_every and step%args.probe_every==0)))
        if should_probe:
            gs=torch.autograd.grad(supervised,params,retain_graph=True,allow_unused=True)
            gk=torch.autograd.grad(args.kd_weight*kd,params,retain_graph=True,allow_unused=True)
            if project:
                combined,info=one_sided_projection(gs,gk)
                for par, grad in zip(params,combined): par.grad=grad
            else:
                info=gradients_info(gs,gk)
                total.backward()
        else:
            total.backward()
        grad_norm=torch.nn.utils.clip_grad_norm_(params,1.0)
        optimizer.step()
        entry={'step':step,'supervised_ce':float(supervised.detach()),
               'kd_kl':float(kd.detach()),'total_loss':float(total.detach()),
               'grad_norm_preclip':float(grad_norm.detach()),
               **diag,**info}
        logs.append(entry)
        if step==1 or step%args.print_every==0:
            print(json.dumps(entry,ensure_ascii=False),flush=True)
    model.save(str(out/'student'))
    meta={**vars(args),'student_checkpoint':str(out/'student'),
          'training_seconds_excluding_mining':time.perf_counter()-start,
          'gpu_peak_memory_allocated_bytes':int(torch.cuda.max_memory_allocated()) if args.device.startswith('cuda') else None,
          'train_split':'SciFact train-fit (SHA256) ONLY',
          'evaluation':'Use ORIGINAL scripts/01_frozen.py on train dev; no dev/test used in selection',
          'warning':'Hypothesis-probing baseline. Hard negatives may contain unjudged positives; no novelty claims. Match optimizer steps and negative candidates.'}
    save_json(out/'run.json',meta)
    save_json(out/'train_log.json',logs)
    print('SAVED:',out/'student')

if __name__=='__main__':main()
