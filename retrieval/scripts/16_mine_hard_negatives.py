"""Mine frozen-student hard negatives on SciFact train-fit; cache teacher vectors.

Run from the ORIGINAL GR2 project root. Absolutely no dev/test labels are used.
Precomputation cost is separate from student training; record it explicitly.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from common import load_scifact, save_json, seed_everything


def encode_vectors(name, texts, device, batch):
    print('Encoding with',name,'n=',len(texts),flush=True)
    model=SentenceTransformer(name,device=device)
    model.eval()
    t=time.perf_counter()
    vectors=model.encode(texts,batch_size=batch,normalize_embeddings=True,
                         convert_to_numpy=True,show_progress_bar=True).astype('float32')
    seconds=time.perf_counter()-t
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return vectors,seconds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data')
    p.add_argument('--student',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--teacher',default='sentence-transformers/all-mpnet-base-v2')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--top-k',type=int,default=30)
    p.add_argument('--temperature',type=float,default=0.1)
    p.add_argument('--out',default='results/next_round/hard_negatives_fit.json')
    p.add_argument('--teacher-cache',default='results/next_round/teacher_fit.npz')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.top_k < 1 or a.batch < 1 or a.temperature <= 0: p.error('Invalid top-k/batch/temperature')
    seed_everything(a.seed)
    docs,queries,qrels=load_scifact(a.data,split='train',subset='fit',limit_queries=0)
    docids=sorted(docs);qids=sorted(queries)
    doc_texts=[docs[d] for d in docids]; query_texts=[queries[q] for q in qids]
    digest=hashlib.sha256('\n'.join(f'{d}:{docs[d]}' for d in docids).encode('utf8')).hexdigest()[:16]
    t0=time.perf_counter()
    sdocs,tsd=encode_vectors(a.student,doc_texts,a.device,a.batch)
    sqs,tsq=encode_vectors(a.student,query_texts,a.device,a.batch)
    scores=sqs@sdocs.T
    negs={}
    for i,qid in enumerate(qids):
        candidate=np.argsort(-scores[i],kind='stable')
        negs[qid]=[docids[j] for j in candidate if docids[j] not in qrels[qid]][:a.top_k]
        if len(negs[qid])<a.top_k:raise RuntimeError('Not enough negatives for '+qid)
    save_json(a.out,{'meta':{'student':a.student,'teacher':a.teacher,'data_split':'SciFact train-fit SHA256',
                              'n_queries':len(qids),'n_docs':len(docids),'top_k':a.top_k,
                              'corpus_digest':digest,'seed':a.seed},'negatives':negs})
    print('Saved negatives:',a.out)
    del scores
    tdocs,ttd=encode_vectors(a.teacher,doc_texts,a.device,a.batch)
    tqs,ttq=encode_vectors(a.teacher,query_texts,a.device,a.batch)
    cache=Path(a.teacher_cache);cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,doc_ids=np.array(docids),query_ids=np.array(qids),
                        doc_vectors=tdocs,query_vectors=tqs,
                        teacher=np.array(a.teacher),corpus_digest=np.array(digest))
    ix={d:j for j,d in enumerate(docids)}
    tmargin=[];smargin=[]
    for i,qid in enumerate(qids):
        pos=sorted(qrels[qid])[0]; neg=negs[qid]
        tmargin.append(float((tqs[i]@tdocs[ix[pos]]-max(tqs[i]@tdocs[ix[d]] for d in neg))/a.temperature))
        smargin.append(float((sqs[i]@sdocs[ix[pos]]-max(sqs[i]@sdocs[ix[d]] for d in neg))/a.temperature))
    screened={
        'n_fit_queries':len(qids),
        'teacher_positive_top1_fraction_in_mined_candidate_set':float(np.mean(np.array(tmargin)>0)),
        'student_positive_top1_fraction_in_mined_candidate_set':float(np.mean(np.array(smargin)>0)),
        'teacher_correct_student_wrong_fraction':float(np.mean((np.array(tmargin)>0)&(np.array(smargin)<=0))),
        'student_correct_teacher_wrong_fraction':float(np.mean((np.array(smargin)>0)&(np.array(tmargin)<=0))),
        'teacher_margin_median_logit_units':float(np.median(tmargin)),
        'student_margin_median_logit_units':float(np.median(smargin)),
        'warning':'This is an IN-SAMPLE candidate-set screen built from frozen student negatives, NOT held-out retrieval evaluation. Unjudged negatives may be relevant.'
    }
    save_json(str(Path(a.out).with_suffix(''))+'_screen.json',screened)
    save_json(str(Path(a.out).with_suffix(''))+'_preprocessing.json',{
        'student_doc_encode_sec':tsd,'student_query_encode_sec':tsq,
        'teacher_doc_encode_sec':ttd,'teacher_query_encode_sec':ttq,
        'total_preprocessing_sec':time.perf_counter()-t0,
        'teacher_cache':str(cache),'teacher_cache_bytes':cache.stat().st_size,
        'screen':screened})
    print(json.dumps(screened,indent=2));print('Saved teacher cache:',cache)

if __name__=='__main__':main()
