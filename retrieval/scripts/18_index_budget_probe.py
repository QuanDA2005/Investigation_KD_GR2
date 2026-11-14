"""Probe *index* compression, NOT neural model pruning or Matryoshka learning.

Compare full fp32, fp16 storage, scalar int8 storage, naive prefixes,
PCA projections fit WITHOUT qrels (only on corpus document vectors).
Evaluation is on the ORIGINAL custom dev split, not test.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from common import load_scifact, retrieval_eval, save_json


def normalize(x):
    x=np.asarray(x,dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def eval_one(docv, queryv, doc_ids, qids, qrels, label, index_bytes, notes):
    metrics,_=retrieval_eval(normalize(docv),normalize(queryv),doc_ids,qids,qrels)
    return {'method':label,'index_bytes':int(index_bytes),
            'index_MiB':round(index_bytes/1024**2,3),
            **metrics,'notes':notes}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data')
    p.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--dims',nargs='+',type=int,default=[128,256])
    p.add_argument('--out',default='results/next_round/index_budget.json')
    a=p.parse_args()
    docs,queries,qrels=load_scifact(a.data,split='train',subset='dev',limit_queries=0)
    docids=sorted(docs);qids=sorted(queries)
    model=SentenceTransformer(a.model,device=a.device);model.eval()
    dv=model.encode([docs[d] for d in docids],normalize_embeddings=True,
                    convert_to_numpy=True,batch_size=a.batch,show_progress_bar=True).astype('float32')
    qv=model.encode([queries[q] for q in qids],normalize_embeddings=True,
                    convert_to_numpy=True,batch_size=a.batch,show_progress_bar=True).astype('float32')
    n,dim=dv.shape
    results=[]
    results.append(eval_one(dv,qv,docids,qids,qrels,'fp32_full',n*dim*4,'Full normalized vectors'))
    results.append(eval_one(dv.astype('float16').astype('float32'),
                            qv.astype('float16').astype('float32'),docids,qids,qrels,
                            'fp16_storage',n*dim*2,'Approximate fp16 storage; float32 scoring'))
    # Per-dimension symmetric scalar quantization. Scales are measured on docs only.
    scale=np.maximum(np.max(np.abs(dv),axis=0),1e-8)/127.
    quant_doc=np.clip(np.rint(dv/scale),-127,127).astype(np.int8)
    quant_query=np.clip(np.rint(qv/scale),-127,127).astype(np.int8)
    results.append(eval_one(quant_doc.astype('float32')*scale,
                            quant_query.astype('float32')*scale,docids,qids,qrels,
                            'int8_scalar_storage',n*dim+dim*4,
                            'Int8 stored vectors plus scales; dequantized fp32 scoring, NO int8 search speed claim'))
    for width in sorted(set(a.dims)):
        if not 1<=width<dim:raise ValueError(f'dim {width} must be between 1 and {dim-1}')
        results.append(eval_one(dv[:,:width],qv[:,:width],docids,qids,qrels,
                   f'naive_prefix_{width}',n*width*4,
                   'Naive truncation; original MiniLM is NOT trained with Matryoshka loss'))
        # Unsupervised PCA, fit on deployed document corpus only, no query labels.
        mu=dv.mean(axis=0,keepdims=True)
        centered=dv-mu
        cov=(centered.T@centered)/max(1,n-1)
        eigenvalues,eigenvectors=np.linalg.eigh(cov)
        order=np.argsort(eigenvalues)[::-1]
        proj=eigenvectors[:,order[:width]]
        pdocs=centered@proj
        pqueries=(qv-mu)@proj
        # Include projection matrix and mean in storage cost for honest accounting.
        memory_bytes=n*width*4+dim*width*4+dim*4
        results.append(eval_one(pdocs,pqueries,docids,qids,qrels,
                 f'pca_{width}',memory_bytes,
                 'PCA fitted on full unlabeled document corpus; PCA projection + mean included; no label leakage'))
    result={
        'model':a.model,'n_docs':n,'n_queries':len(qids),'base_dim':dim,
        'split':'SciFact train/custom dev 169 queries','results':results,
        'warning':'Vector index bytes are raw payload estimates, excluding ANN metadata, pointers, tokenizer/model weights, and runtime allocation. No measured edge latency or encoder compression. PCA uses corpus input only.'}
    save_json(a.out,result)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
