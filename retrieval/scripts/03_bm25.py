"""Lexical baseline for the same BEIR SciFact query/dev subset; not dense/KD."""
import argparse,json,re,time
from pathlib import Path
from rank_bm25 import BM25Okapi
from common import load_scifact,ndcg_at_k,recall_at_k,save_json
from trace_utils import section,text_preview,explain

def tokenize(s): return re.findall(r"\b\w+\b",s.casefold())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='data');ap.add_argument('--download',action='store_true')
    ap.add_argument('--split',choices=['train','test'],default='train')
    ap.add_argument('--subset',choices=['fit','dev','all'],default='dev')
    ap.add_argument('--limit-queries',type=int,default=30)
    ap.add_argument('--out',default='results/bm25_dev.json')
    ap.add_argument('--explain',action='store_true')
    args=ap.parse_args()
    docs,queries,qrels=load_scifact(args.data,args.split,args.download,args.limit_queries,args.subset)
    dids=sorted(docs);qids=sorted(queries)
    if args.explain:
        section('BM25-INPUT','KHO TAI LIEU & TRUY VAN','BM25 khong co neural encoder, khong student/teacher, khong KD')
        print('  Corpus docs=',len(dids),'queries=',len(qids))
        text_preview('sample query',queries[qids[0]])
        print('  Tokens:',tokenize(queries[qids[0]]))
    started=time.perf_counter()
    bm=BM25Okapi([tokenize(docs[k]) for k in dids])
    values=[];errors=[]
    for qid in qids:
        scores=bm.get_scores(tokenize(queries[qid]))
        ranked=[dids[j] for j in scores.argsort()[-10:][::-1]]
        if args.explain and qid==qids[0]:
            section('BM25-RANK','LEXICAL SCORING TF/IDF/LENGTH NORMALIZATION -> RANK','BM25 is a lexical, no-embedding comparison')
            print('  top10 IDs:',ranked)
            print('  relevant gold IDs:',sorted(qrels[qid]))
            print('  BM25 reference: Robertson & Zaragoza (2009) https://doi.org/10.1561/1500000019')
        values.append((ndcg_at_k(ranked,qrels[qid]),recall_at_k(ranked,qrels[qid])))
        errors.append({'qid':qid,'top10':ranked,'positives':sorted(qrels[qid])})
    import numpy as np
    result={'model':'BM25Okapi (rank-bm25, regex lowercased tokenizer)','split':args.split,'subset':args.subset,
      'ndcg@10':float(np.mean([r[0] for r in values])),'recall@10':float(np.mean([r[1] for r in values])),
      'n_queries':len(qids),'n_documents':len(dids),'elapsed_seconds_corpus_and_queries':time.perf_counter()-started,
      'note':'Baseline prototype tokenizer; NOT production BM25 with stemmer/preprocessing'}
    print(json.dumps(result,indent=2));save_json(args.out,result)
    save_json(str(Path(args.out).with_suffix(''))+'_ranked.json',errors)
if __name__=='__main__':main()
