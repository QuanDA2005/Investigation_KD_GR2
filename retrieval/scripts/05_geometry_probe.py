"""Frozen geometry diagnostics for teacher/student on the SAME unlabeled texts.
Different embedding dimensions are valid because only pairwise geometry is compared.
Linear CKA implemented as ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F).
This is a baseline diagnostic, not a new KD loss.
Usage: python scripts/05_geometry_probe.py --download --limit 80
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from common import load_scifact
from trace_utils import section,explain,text_preview

def normalize(x): return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def relational_mse(x,y):
    a=normalize(x)@normalize(x).T;b=normalize(y)@normalize(y).T
    mask=~np.eye(len(a),dtype=bool)
    return float(np.square(a[mask]-b[mask]).mean())
def cka(x,y):
    xc=x-x.mean(axis=0,keepdims=True); yc=y-y.mean(axis=0,keepdims=True)
    numerator=np.linalg.norm(xc.T@yc,ord='fro')**2
    den=np.linalg.norm(xc.T@xc,ord='fro')*np.linalg.norm(yc.T@yc,ord='fro')
    return float(numerator/max(den,1e-12))
def upper_tri(x): return x[np.triu_indices(len(x),1)]
def diagnostics(x,y):
    xt=normalize(x);ys=normalize(y)
    r1=xt@xt.T;r2=ys@ys.T
    return {'cross_space_linear_CKA':cka(xt,ys),'relational_cosine_MSE':relational_mse(xt,ys),
      'pairwise_similarity_rank_spearman':float(spearmanr(upper_tri(r1),upper_tri(r2)).statistic)}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--teacher',default='sentence-transformers/all-mpnet-base-v2')
    ap.add_argument('--student',default='sentence-transformers/all-MiniLM-L6-v2')
    ap.add_argument('--data',default='data');ap.add_argument('--download',action='store_true')
    ap.add_argument('--limit',type=int,default=80);ap.add_argument('--out',default='results/geometry_probe.json')
    ap.add_argument('--device',default='cpu');ap.add_argument('--explain',action='store_true');args=ap.parse_args()
    if args.limit<4:raise ValueError('At least 4 texts needed')
    _,query,_=load_scifact(args.data,'train',args.download,0,'dev')
    selected=[query[k] for k in sorted(query)[:args.limit]]
    result={'n_texts':len(selected),'split':'train-query-hash-dev','models':[args.teacher,args.student]}
    if args.explain:
        section('GEO-INPUT','SAME TEXTS -> TWO DIFFERENT ENCODERS','No training and no qrels labels used to optimize model')
        for t in selected[:2]: text_preview('selected text',t)
    arrays=[]
    for model in (args.teacher,args.student):
        encoder=SentenceTransformer(model,device=args.device)
        arr=encoder.encode(selected,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        arrays.append(arr)
        if args.explain:explain(model+' embeddings',arr,max_items=6)
        del encoder
    result.update(diagnostics(arrays[0],arrays[1]))
    if args.explain:
        section('GEO-MATH','SIMILARITIES / CKA / RELATION MSE','CKA: Kornblith et al., ICML 2019; relation: Tung&Mori ICCV 2019')
        explain('Teacher Q-Q Gram',normalize(arrays[0])@normalize(arrays[0]).T,max_items=9)
        explain('Student Q-Q Gram',normalize(arrays[1])@normalize(arrays[1]).T,max_items=9)
        print('  CKA source: https://proceedings.mlr.press/v97/kornblith19a.html')
        print('  Pairwise similarity KD: https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html')
    result['note']='Exploratory geometry comparison; CKA does not imply causal task benefit. Cannot claim a gap without nearest prior works.'
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
