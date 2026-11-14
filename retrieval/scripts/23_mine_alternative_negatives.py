"""Create fit-only negative pools: random, BM25, or BM25+dense hybrid.

Requires existing teacher_fit.npz created with 16_mine_hard_negatives.py;
this script DOES NOT recompute teacher embeddings. Use identical top-k and training
steps to compare negative-pool strategies. No dev/test labels used in mining.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path
import numpy as np
from common import load_scifact,save_json


def tokenize(s):
    return re.findall(r"\w+",s.lower(),flags=re.UNICODE)


def make_pool(docs,queries,qrels,strategy,top_k,seed,dense=None):
    rng=random.Random(seed)
    doc_ids=sorted(docs);output={}
    if strategy in ('bm25','hybrid'):
        from rank_bm25 import BM25Okapi
        bm=BM25Okapi([tokenize(docs[d]) for d in doc_ids])
    else:bm=None
    for k,q in enumerate(sorted(queries)):
        positives=qrels[q]
        if strategy=='random':
            candidates=rng.sample([d for d in doc_ids if d not in positives],top_k)
        else:
            scores=np.asarray(bm.get_scores(tokenize(queries[q])))
            indices=np.argsort(-scores,kind='stable')
            ranked=[doc_ids[i] for i in indices if doc_ids[i] not in positives]
            if strategy=='bm25':candidates=ranked[:top_k]
            else:
                if dense is None or q not in dense:raise ValueError('Hybrid requires dense-mining JSON for every query')
                target_dense=(top_k+1)//2;target_bm=top_k-target_dense
                candidates=[]
                for seq,limit in ((dense[q],target_dense),(ranked,target_bm)):
                    count=0
                    for d in seq:
                        if d not in positives and d not in candidates:
                            candidates.append(d);count+=1
                            if count==limit:break
                # Fill shortages, never duplicate negatives.
                for d in ranked:
                    if len(candidates)==top_k:break
                    if d not in positives and d not in candidates:candidates.append(d)
        if len(candidates)<top_k:raise RuntimeError(f'Pool {q} has insufficient negatives')
        output[q]=candidates
        if (k+1)%160==0:print(f'Processed {k+1}/{len(queries)} fit queries',flush=True)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strategy',choices=['random','bm25','hybrid'],required=True)
    p.add_argument('--dense-negatives',default='results/next_round/hard_negatives_fit.json')
    p.add_argument('--teacher-cache',default='results/next_round/teacher_fit.npz')
    p.add_argument('--data',default='data');p.add_argument('--top-k',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--student',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--teacher',default='sentence-transformers/all-mpnet-base-v2')
    p.add_argument('--out',default=None)
    a=p.parse_args()
    if a.top_k<1: p.error('top-k must be positive')
    docs,queries,qrels=load_scifact(a.data,split='train',subset='fit',limit_queries=0)
    digest=hashlib.sha256('\n'.join(f'{d}:{docs[d]}' for d in sorted(docs)).encode('utf8')).hexdigest()[:16]
    dense=None
    if a.strategy=='hybrid':
        source=json.loads(Path(a.dense_negatives).read_text(encoding='utf8'))
        if source['meta']['corpus_digest']!=digest or set(source['negatives'])!=set(queries):raise ValueError('Dense pool mismatch')
        dense=source['negatives']
    if not Path(a.teacher_cache).is_file():raise FileNotFoundError('Run script 16 first to create teacher cache')
    with np.load(a.teacher_cache,allow_pickle=False) as c:
        if str(c['corpus_digest'])!=digest or str(c['teacher'])!=a.teacher:
            raise ValueError('Teacher cache is incompatible with corpus or teacher')
    neg=make_pool(docs,queries,qrels,a.strategy,a.top_k,a.seed,dense)
    out=a.out or f'results/extended/negatives_{a.strategy}_fit_seed{a.seed}.json'
    meta={'student':a.student,'teacher':a.teacher,'data_split':'SciFact train-fit SHA256',
        'strategy':a.strategy,'n_queries':len(queries),'n_docs':len(docs),'top_k':a.top_k,
        'corpus_digest':digest,'seed':a.seed,'warning':'Fit-only negatives, unknown positives may exist.'}
    save_json(out,{'meta':meta,'negatives':neg});print('Saved:',out)

if __name__=='__main__':main()
