"""Audit a SciFact train-fit-only negative pool, without training or test labels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from common import load_scifact,save_json


def audit_pool(pool,docs,queries,qrels):
    meta=pool['meta'];mapping=pool['negatives']
    digest=hashlib.sha256('\n'.join(f'{d}:{docs[d]}' for d in sorted(docs)).encode('utf8')).hexdigest()[:16]
    if meta['corpus_digest']!=digest or meta['data_split']!='SciFact train-fit SHA256':
        raise ValueError('Wrong corpus or split; DO NOT run on dev/test data')
    if set(mapping)!=set(queries): raise ValueError('Query IDs differ from training-fit set')
    lengths=[];duplicated=0;labeled_positive_leaks=0;non_docs=0
    for q,negative_ids in mapping.items():
        lengths.append(len(negative_ids));duplicated+=len(negative_ids)-len(set(negative_ids))
        labeled_positive_leaks+=sum(d in qrels[q] for d in negative_ids)
        non_docs+=sum(d not in docs for d in negative_ids)
    if non_docs:raise ValueError('Pool contains unknown document IDs')
    return {'strategy':meta.get('strategy','dense_student'), 'n_queries':len(mapping),
        'negatives_per_query_min':min(lengths),'negatives_per_query_max':max(lengths),
        'duplicated_entries':duplicated,'known_positive_leaks':labeled_positive_leaks,
        'warning':'A zero known-positive leak DOES NOT prove there are no false negatives (SciFact qrels incomplete).'}


def teacher_margin_screen(pool,teacher_cache,qrels):
    with np.load(teacher_cache,allow_pickle=False) as f:
        if str(f['corpus_digest'])!=pool['meta']['corpus_digest']:
            raise ValueError('Teacher cache is from a different corpus')
        qids=list(f['query_ids'].astype(str)); dids=list(f['doc_ids'].astype(str))
        qvec=f['query_vectors'].copy(); dvec=f['doc_vectors'].copy()
    qi={k:i for i,k in enumerate(qids)};di={k:i for i,k in enumerate(dids)}
    margins=[]
    for q,nds in pool['negatives'].items():
        if not nds:continue
        positive=sorted(qrels[q])[0]
        if q not in qi or positive not in di:raise ValueError('Missing teacher cache vector')
        pos=float(qvec[qi[q]]@dvec[di[positive]])
        neg=max(float(qvec[qi[q]]@dvec[di[d]]) for d in nds)
        margins.append(pos-neg)
    return {'fraction_teacher_positive_above_all_pool_negatives':float(np.mean(np.array(margins)>0)),
      'median_cosine_positive_minus_hardest_negative':float(np.median(margins)),
      'warning':'Candidate-pool-relative margin, not an independent generalization metric.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool',default='results/next_round/hard_negatives_fit.json')
    p.add_argument('--teacher-cache',default='results/next_round/teacher_fit.npz')
    p.add_argument('--data',default='data')
    p.add_argument('--out',default='results/extended/negative_pool_audit.json')
    a=p.parse_args()
    docs,queries,qrels=load_scifact(a.data,split='train',subset='fit',limit_queries=0)
    pool=json.loads(Path(a.pool).read_text(encoding='utf8'))
    out=audit_pool(pool,docs,queries,qrels)
    if Path(a.teacher_cache).is_file():out['teacher_screen']=teacher_margin_screen(pool,a.teacher_cache,qrels)
    save_json(a.out,out)
    print(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
