"""No-training PCA/spectral-tail diagnostic for SciFact retrieval.

Runs on CPU after the PREVIOUSLY DELIVERED scripts/16_mine_hard_negatives.py
has created results/next_round/teacher_fit.npz (cached teacher vectors).

Example (execute from GR2 project root):
  python GR2_GAP_EVIDENCE_2026_11_15/spectral_retrieval_probe.py \
      --cache results/next_round/teacher_fit.npz --data data \
      --out results/gap_audit/spectral_train_fit.json

IMPORTANT: 640 train-fit queries only! In-sample diagnosis, NOT heldout evidence.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np


def retrieval_eval(query_vectors, doc_vectors, query_ids, doc_ids, qrels, chunk=128):
    # Both input matrices must be L2-normalized; exact dot-product ranking.
    dmap = {str(d): i for i, d in enumerate(doc_ids)}
    res = []
    for start in range(0, len(query_ids), chunk):
        scores = query_vectors[start:start+chunk] @ doc_vectors.T
        order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
        for i, rank in enumerate(order):
            qid = str(query_ids[start+i]); pos = set(map(str, qrels[qid]))
            hits = [str(doc_ids[k]) in pos for k in rank]
            idcg = sum(1 / np.log2(x+2) for x in range(min(len(pos),10)))
            ndcg = sum(1 / np.log2(x+2) for x,hit in enumerate(hits) if hit) / idcg if idcg else 0.
            recall = sum(hits) / len(pos) if pos else 0.
            res.append({'qid':qid, 'ndcg':float(ndcg), 'recall':float(recall)})
    return res


def norm(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',default='results/next_round/teacher_fit.npz')
    p.add_argument('--data',default='data')
    p.add_argument('--out',default='results/gap_audit/spectral_train_fit.json')
    p.add_argument('--qrels-json',default=None,help='Optional explicit mapping query_id -> [positive IDs]')
    p.add_argument('--dims',nargs='*',type=int,default=[32,64,128,256,384,512])
    p.add_argument('--etas',nargs='*',type=float,default=[0.5,0.75,0.85,0.95,0.99])
    args=p.parse_args()
    if args.qrels_json:
        qrels=json.loads(Path(args.qrels_json).read_text(encoding='utf-8'))
    else:
        sys.path.insert(0,str(Path.cwd()/'scripts'))
        from common import load_scifact
        _, _, qrels=load_scifact(args.data,split='train',subset='fit',limit_queries=0)
    with np.load(args.cache,allow_pickle=False) as arr:
        q=arr['query_vectors'].astype('float64'); d=arr['doc_vectors'].astype('float64')
        qids=arr['query_ids'].astype(str).tolist(); dids=arr['doc_ids'].astype(str).tolist()
    if set(qids) != set(qrels):raise ValueError('Teacher cache is not exactly training-fit qrels; cannot continue')
    if q.shape[1] != d.shape[1]:raise ValueError('Query/doc teacher dims mismatch')
    if any(not set(map(str, qrels[qid])).issubset(set(dids)) for qid in qids):
        raise ValueError('A gold document is absent from cache corpus')
    center=d.mean(axis=0,keepdims=True)
    q0=q-center; d0=d-center
    # eigendecompose document covariance, unsupervised; NO qrels used to find axes.
    cov=d0.T@d0 / max(1,len(d0)-1)
    evals,evecs=np.linalg.eigh(cov)
    order=np.argsort(-evals)
    evals=np.maximum(evals[order],0.0)
    evecs=evecs[:,order]
    cume=np.cumsum(evals)/max(np.sum(evals),1e-12)
    original=retrieval_eval(norm(q),norm(d),qids,dids,qrels)
    centered=retrieval_eval(norm(q0),norm(d0),qids,dids,qrels)
    report={'task':'train-fit spectral diagnostics (no training, not heldout)',
            'model':'teacher_fit.npz (check teacher identity from cache metadata)',
            'n_queries':len(qids),'n_docs':len(dids), 'embedding_dim':q.shape[1],
            'original_ndcg10':float(np.mean([x['ndcg'] for x in original])),
            'original_recall10':float(np.mean([x['recall'] for x in original])),
            'centered_ndcg10':float(np.mean([x['ndcg'] for x in centered])),
            'centered_recall10':float(np.mean([x['recall'] for x in centered])),
            'variants':[],
            'warning':'Doc-covariance PCA fitted on training corpus only; metrics are IN-SAMPLE train-fit diagnostics. Do not claim novelty or dev/test gains.'}
    def add_variant(name, k, basis, energy):
        qq=norm(q0@basis);dd=norm(d0@basis)
        each=retrieval_eval(qq,dd,qids,dids,qrels)
        report['variants'].append({'name':name,'k':k,'energy_fraction':float(energy),
          'ndcg10':float(np.mean([x['ndcg'] for x in each])),
          'recall10':float(np.mean([x['recall'] for x in each])),
          'query_count_worse_than_centered':sum(x['ndcg']<y['ndcg'] for x,y in zip(each,centered)),
          'query_count_better_than_centered':sum(x['ndcg']>y['ndcg'] for x,y in zip(each,centered))})
    for eta in args.etas:
        if not 0 < eta <= 1:raise ValueError('eta must be in (0,1]')
        k=min(len(evals),int(np.searchsorted(cume,eta)+1))
        add_variant(f'top_energy_{eta:.2f}',k,evecs[:,:k],float(cume[k-1]))
    for k in args.dims:
        if not (1<=k<=q.shape[1]):continue
        add_variant(f'top_{k}',k,evecs[:,:k],float(cume[k-1]))
        # 'tail' alone is NOT a deployable compressed variant; tests if rare directions carry retrieval signal.
        add_variant(f'tail_{k}',k,evecs[:,-k:],float(np.sum(evals[-k:])/max(1e-12,np.sum(evals))))
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',out,'\nOriginal nDCG@10',report['original_ndcg10'],'centered',report['centered_ndcg10'])
    for v in report['variants']:print(v['name'],v['k'],'nDCG@10=',round(v['ndcg10'],6),'Recall@10=',round(v['recall10'],6))

if __name__=='__main__':main()
