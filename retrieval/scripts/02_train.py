"""Matched-budget SciFact train-only PILOT: supervised vs retrieval-score KD vs relation KD.
This trains the student encoder, NOT the teacher. It is not a reproduction of EMO/TALAS/LEAF.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from common import load_scifact,seed_everything,save_json
from trace_utils import section,explain,text_preview,token_details

def encode_trainable(model,texts,device):
    toks=model.tokenize(texts)
    tokens = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in toks.items()
    }
    return F.normalize(model(tokens)['sentence_embedding'],p=2,dim=-1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--method',choices=['sft','output_mse','score_kd','relation_kd'],required=True)
    ap.add_argument('--student',default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--teacher',default='sentence-transformers/all-mpnet-base-v2')
    ap.add_argument('--data',default='data');ap.add_argument('--download',action='store_true')
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--steps',type=int,default=100)
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--lr',type=float,default=2e-5)
    ap.add_argument('--projection-head',action='store_true',help='Add same projection as output_mse for matched control')
    ap.add_argument('--kd_weight',type=float,default=.5);ap.add_argument('--temperature',type=float,default=.1)
    ap.add_argument('--out',default=None)
    ap.add_argument('--explain',action='store_true',help='Trace 1-2 real training steps in Vietnamese')
    ap.add_argument('--explain-steps',type=int,default=1,help='Print first N steps (1-2 recommended)')
    ap.add_argument('--projection-dim',type=int,default=768,help='SFT projection head dimension; match teacher embedding dim (default 768)')
    args=ap.parse_args();seed_everything(args.seed)
    if args.steps<=0 or args.batch<2:raise ValueError('steps>0 and batch>=2 are needed')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    docs,queries,qrels=load_scifact(args.data,split='train',download=args.download,limit_queries=0,subset='fit')
    # Exactly one positive document per query for a simple one-to-one in-batch CE.
    pairs=[(q,sorted(rels)[0]) for q,rels in sorted(qrels.items()) if rels]
    if len(pairs)<args.batch:raise ValueError('Insufficient labeled training queries')
    if args.explain:
        section('DATA','SCI FACT TRAIN-FIT ONLY','Chi query labels fit duoc dung de tinh loss')
        print('  documents=',len(docs),'training query pairs=',len(pairs),'batch size=',args.batch)
        print('  first 3 (query_id,positive_doc_id) pairs:',pairs[:3])
        if pairs:
            text_preview('example query',queries[pairs[0][0]])
            text_preview('example positive document',docs[pairs[0][1]])
    student=SentenceTransformer(args.student,device=device);student.train()
    teacher=None
    if args.method!='sft':
        teacher=SentenceTransformer(args.teacher,device=device);teacher.eval()
        for p in teacher.parameters():p.requires_grad_(False)
    if args.method=='output_mse' or args.projection_head:
        from sentence_transformers import models
        d_s=student.get_sentence_embedding_dimension()
        d_t=teacher.get_sentence_embedding_dimension() if teacher is not None else args.projection_dim
        if args.explain:print('  Projection head dim',d_s,'->',d_t,'(when SFT+projection, teacher is NOT loaded)')
        projection=models.Dense(in_features=d_s,out_features=d_t,bias=False,activation_function=torch.nn.Identity())
        student.add_module('kd_projection',projection.to(device))
    optim=torch.optim.AdamW(student.parameters(),lr=args.lr)
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    if args.explain:
        section('MODEL','TEACHER and STUDENT SETUP','SFT has no teacher; KD has frozen teacher and trainable student')
        print('  device=',device, 'student=',args.student,'teacher=',args.teacher if teacher is not None else '(not loaded)')
        print('  student params=',sum(p.numel() for p in student.parameters()))
        if teacher is not None:print('  teacher params=',sum(p.numel() for p in teacher.parameters()),'all frozen?',all(not p.requires_grad for p in teacher.parameters()))
        print('  method=',args.method,'learning_rate=',args.lr,'temperature=',args.temperature,'kd_weight=',args.kd_weight)
    logs=[];started=time.perf_counter()
    for step in range(args.steps):
        # Same seed and sequence of training pairs across methods; positive document IDs unique in batch.
        chosen=[];seen_docs=set();tries=0
        while len(chosen)<args.batch and tries<args.batch*100:
            q,d=pairs[random.randrange(len(pairs))];tries+=1
            if d not in seen_docs and q not in [x[0] for x in chosen]:chosen.append((q,d));seen_docs.add(d)
        if len(chosen)<args.batch:raise RuntimeError('Cannot sample distinct positive docs')
        a=[queries[q] for q,d in chosen]; b=[docs[d] for q,d in chosen]
        show=args.explain and step<args.explain_steps
        if show:
            section('BATCH',f'TRAINING STEP {step+1}: PICK A BATCH','Actual query-doc positives sampled; other doc columns act as negatives')
            print('  chosen query-doc IDs:',chosen)
            text_preview('  q[0]',a[0]);text_preview('  d+[0]',b[0])
            token_details(student,a[0],device,'STUDENT TOKENIZATION OF ONE REAL QUERY')
        optim.zero_grad(set_to_none=True)
        sq=encode_trainable(student,a,device);sd=encode_trainable(student,b,device)
        score=sq@sd.T / args.temperature
        if show:
            section('STUDENT','STUDENT FORWARD: TOKEN IDS -> (transformer/pooling) -> EMBEDDINGS')
            explain('student queries [B,D]',sq)
            explain('student positive documents [B,D]',sd)
            section('SCORE','B×B QUERY-DOC SCORE MATRIX / temperature','Each row one query, columns are batch documents. Diagonal are label positives.')
            explain('student scores [B,B]',score,max_items=min(args.batch**2,12))
        gold=torch.arange(len(chosen),device=device)
        # InfoNCE / in-batch negatives. Some off-diagonal pairs can be false negatives.
        # In-batch query-document cross entropy: dual-encoder retrieval family DPR (EMNLP 2020)
        # https://aclanthology.org/2020.emnlp-main.550/ (not a faithful replication).
        supervised=F.cross_entropy(score,gold)
        if show:
            explain('gold labels [0,1,...]',gold)
            explain('student probability per query',F.softmax(score,dim=1),max_items=min(args.batch**2,12))
            print('  supervised cross entropy =',float(supervised.item()),'source: DPR https://aclanthology.org/2020.emnlp-main.550/')
        kd=score.new_zeros(())
        if args.method!='sft':
            with torch.no_grad():
                tq=encode_trainable(teacher,a,device);td=encode_trainable(teacher,b,device)
                t_scores=tq@td.T / args.temperature
            if show:
                section('TEACHER','FROZEN TEACHER: SAME QUERY & DOC TEXTS','teacher no_grad: no student labels used to update teacher')
                explain('teacher query embeddings',tq)
                explain('teacher doc embeddings',td)
                explain('teacher q-d scores',t_scores)
                print('  teacher param grads absent?',all(p.grad is None for p in teacher.parameters()))
            if args.method=='output_mse':
                # Output sentence embedding regression KD FAMILY: Reimers & Gurevych EMNLP 2020
                # https://aclanthology.org/2020.emnlp-main.365/
                # Our choice of q AND d MSE, normalized projected vectors, 0.5 etc is custom pilot.
                kd=0.5*(F.mse_loss(sq,tq)+F.mse_loss(sd,td))
            elif args.method=='score_kd':
                # KL of teacher-vs-student score distributions: broad lineage Hinton 2015 (soft targets)
                # https://arxiv.org/abs/1503.02531 ; retrieval listwise distillation RocketQAv2 2021
                # https://aclanthology.org/2021.emnlp-main.224/
                # This FIXED teacher, candidate-set KL is our own baseline variant; no T^2 scaling here.
                kd=F.kl_div(F.log_softmax(score,dim=-1),F.softmax(t_scores,dim=-1),reduction='batchmean')
            else:
                # Pairwise structure within queries and documents: dimension-independent.
                # Pairwise similarity matrix transfer: Tung & Mori, Similarity-Preserving KD, ICCV 2019
                # https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html
                # DIFFERENT from RKD's distance-wise and angle-wise loss https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html
                # Our q-q PLUS d-d Gram MSE is a simplified educational design, not exact SPKD.
                kd=0.5*(F.mse_loss(sq@sq.T,tq@tq.T)+F.mse_loss(sd@sd.T,td@td.T))
        # Combined loss: our experimental choice lambda default 0.5, NOT paper-prescribed.
        loss=supervised+args.kd_weight*kd
        if show:
            section('LOSS','COMBINE SUPERVISED AND KD LOSS','lambda is a configurable design choice; must check component gradients, not just loss magnitude')
            print(f'  Lsup={float(supervised.item()):.8f}  Lkd={float(kd.item()):.8f}  lambda={args.kd_weight}')
            print(f'  Total={float(loss.item()):.8f} method={args.method}')
            if args.method=='output_mse':print('  SOURCE family: https://aclanthology.org/2020.emnlp-main.365/; this MSE mean reduction is a simplified design')
            if args.method=='score_kd':
                explain('P_teacher = softmax(T scores)',F.softmax(t_scores,dim=1),max_items=min(args.batch**2,12))
                explain('P_student = softmax(S scores)',F.softmax(score,dim=1),max_items=min(args.batch**2,12))
                print('  SOURCE family: RocketQAv2 https://aclanthology.org/2021.emnlp-main.224/; current fixed KL simplified')
            if args.method=='relation_kd':
                explain('query relation TEACHER',tq@tq.T,max_items=min(args.batch**2,12))
                explain('query relation STUDENT',sq@sq.T,max_items=min(args.batch**2,12))
                print('  SOURCE family: SPKD https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html')
        before=next(student.parameters()).detach().clone() if show else None
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        loss.backward()
        if show:
            section('BACKWARD','COMPUTE GRADIENTS FOR STUDENT ONLY')
            first=next(student.parameters())
            print('  student first parameter shape:',tuple(first.shape),'grad None?',first.grad is None)
            print('  student first grad norm:',float(first.grad.norm().item()) if first.grad is not None else None)
            print('  teacher grad all None:',(all(p.grad is None for p in teacher.parameters()) if teacher else '(no teacher)'))
        grad_norm=torch.nn.utils.clip_grad_norm_(student.parameters(),1.0)
        optim.step()
        if show:
            section('UPDATE','OPTIMIZER STEP -> STUDENT WEIGHTS CHANGED')
            first=next(student.parameters())
            print('  global preclip grad norm:',float(grad_norm.item()))
            print('  ||student first_param_after-before||:',float((first.detach()-before).norm().item()))
            print('  Train loss can go down while retrieval metric does not improve. Evaluate on heldout dev.')
        item={'step':step+1,'train_supervised_ce':float(supervised.item()),'train_kd_loss':float(kd.item()),'train_total':float(loss.item())}
        logs.append(item)
        if (step+1)%20==0 or step==0:print(item)
    out=Path(args.out or f'results/{args.method}_seed{args.seed}')
    out.mkdir(parents=True,exist_ok=True)
    student.save(str(out/'student'))
    metadata=vars(args)|{'device':device,'training_time_sec':time.perf_counter()-started,'n_positive_query_pairs':len(pairs),'gpu_peak_memory_allocated_bytes':int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        'benchmark_split_for_training':'SciFact train, SHA256 fit=80% subset only','student_projection_to_teacher_dim':bool(args.method=='output_mse' or args.projection_head),
        'warning':'Training losses alone do not imply retrieval gains. Compare on same HELD-OUT evaluation protocol; run seed repeats and no-KD controls.'}
    save_json(out/'run.json',metadata);save_json(out/'train_log.json',logs)
    print('Saved trained encoder',out/'student')
if __name__=='__main__':main()
