"""Real BEIR SciFact baseline. Run --split train during exploration; never tune on test."""
import argparse,hashlib,time,platform,json
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from common import load_scifact,retrieval_eval,save_json,seed_everything
from trace_utils import section, token_details, explain, text_preview

def encode(model,texts,batch):
    return model.encode(texts,batch_size=batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True).astype('float32')

def evaluate(name,args):
    docs,qs,qrels=load_scifact(args.data,split=args.split,download=args.download,limit_queries=args.limit_queries,subset=args.subset)
    if args.explain:
        section('DATA','SciFact INPUT / DATASET / LABELS','Corpus la kho tai lieu; qrels la nhan danh gia dung, KHONG phai corpus')
        print('  so document=',len(docs),'so query eval=',len(qs),'so query co qrels=',len(qrels))
        q0=next(iter(sorted(qs)))
        text_preview('Query ID '+q0,qs[q0]);print('  Gold relevant document IDs:',sorted(qrels[q0]))
        d0=next(iter(sorted(docs)));text_preview('Corpus document '+d0,docs[d0])
        print('  Split:',args.split,'subset:',args.subset, '(dev = custom 20 percent of train queries)')
    model=SentenceTransformer(name,device=args.device)
    if args.explain:
        section('MODEL','FROZEN MODEL LOAD: '+name,'Pretrained checkpoint -> encoder; no optimizer, no backward')
        for modname,mod in model.named_children():print('  module:',modname,mod.__class__.__name__)
        print('  embedding_dimension:',model.get_sentence_embedding_dimension())
        print('  num_parameters:',sum(p.numel() for p in model.parameters()))
        token_details(model,qs[sorted(qs)[0]],args.device)

    doc_ids=sorted(docs);qid=sorted(qs)
    cache_dir=Path(args.cache); cache_dir.mkdir(parents=True,exist_ok=True)
    # Cache keys include model and corpus text content
    corpus_fingerprint=hashlib.sha256(('\n'.join(f'{i}:{docs[i]}' for i in doc_ids)).encode()).hexdigest()[:12]
    tag=hashlib.sha256(name.encode()).hexdigest()[:12]
    path=cache_dir/f'docs_{tag}_{corpus_fingerprint}.npz'
    if path.exists() and not args.no_cache:
        vectors=np.load(path)['vectors']; doc_time=0.0
        print('Read cached document embeddings',path)
    else:
        t=time.perf_counter(); vectors=encode(model,[docs[k] for k in doc_ids],args.batch)
        doc_time=time.perf_counter()-t
        np.savez_compressed(path,vectors=vectors)
    if args.explain:
        section('DOCS','DOCS TEXTS -> TOKENIZER -> ENCODER -> POOL -> DOCUMENT EMBEDDINGS',
                'N documents duoc ma hoa tuong ung N vectors. Chi in gioi han gia tri.')
        explain('corpus_embeddings',vectors,max_items=6)
        print('  Cache path:',str(path))
    t=time.perf_counter(); qvec=encode(model,[qs[k] for k in qid],args.batch)
    query_total=time.perf_counter()-t
    if args.explain:
        section('QUERIES','QUERY TEXTS -> ENCODER -> EMBEDDING MATRIX','Cung checkpoint voi document encoder; B queries produce B vectors')
        explain('query_embeddings',qvec,max_items=7)
        sim=qvec[:1]@vectors.T
        ids=np.argsort(-sim[0])[:5]
        section('RANK','ONE QUERY vs ALL DOCUMENTS','Cosine = dot product because vectors are L2 normalized')
        for j in ids:
            doc_id=doc_ids[j]
            print(f'    doc_id={doc_id} cosine={sim[0,j]:.5f} relevant={doc_id in qrels[qid[0]]}')
            text_preview('    doc_content',docs[doc_id],110)
        print('    Gold IDs for that query =',sorted(qrels[qid[0]]))
    # Warmup + batch=1 CPU timing on first queries; NOT a target-device benchmark
    cpu=SentenceTransformer(name,device='cpu')
    sample=[qs[k] for k in qid[:min(32,len(qid))]]
    if not sample: raise ValueError('No labeled queries')
    for x in sample[:3]:cpu.encode(x,normalize_embeddings=True,show_progress_bar=False)
    query_ms=[]
    for x in sample:
        t=time.perf_counter();cpu.encode(x,normalize_embeddings=True,show_progress_bar=False)
        query_ms.append((time.perf_counter()-t)*1000)
    metrics,err=retrieval_eval(vectors,qvec,doc_ids,qid,qrels,return_errors=True)
    if args.explain:
        section('METRIC','RANKING -> NDCG@10 AND RECALL@10','nDCG: relevant document rank weighted by 1/log2(rank+1). Recall: relevant docs retrieved / all relevant docs.')
        print('  metrics:',metrics)
        print('  CPU batch1 benchmark measured separately; not real mobile IoT benchmark')
    params=sum(p.numel() for p in model.parameters())
    metrics.update({'model':name,'split':args.split,'subset':args.subset,'n_docs':len(doc_ids),'model_params':params,
      'embedding_dim':int(vectors.shape[1]), 'runtime_device':args.device,'cpu':platform.processor(),
      'cpu_p50_ms':float(np.percentile(query_ms,50)),'cpu_p95_ms':float(np.percentile(query_ms,95)),
      'gpu_or_cpu_query_seconds':query_total,'corpus_embed_seconds_this_run':doc_time,
      'model_max_seq_length':model.max_seq_length,
      'note':'CPU times on THIS computer; not portable or on-device evidence. Model params != model file MiB.'})
    # Avoid reusing teacher caches across incompatible model updates; inspect HF revision in production.
    return metrics,err

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',default=['sentence-transformers/all-mpnet-base-v2','sentence-transformers/all-MiniLM-L6-v2'])
    p.add_argument('--data',default='data');p.add_argument('--download',action='store_true')
    p.add_argument('--split',default='train',choices=['train','dev','test'])
    p.add_argument('--subset',default='dev',choices=['all','fit','dev'],help='For SciFact train: SHA256-based 80/20 query partition; dev held out of our training')
    p.add_argument('--limit-queries',type=int,default=30)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--explain',action='store_true',help='In them tung pha data->token->embed->rank->metric (khong print het 5000 docs)')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--cache',default='data/cache')
    p.add_argument('--no-cache',action='store_true');p.add_argument('--out',default='results/frozen_train.json')
    args=p.parse_args();seed_everything(42)
    if args.split=='test':
        if args.subset!='all':raise ValueError('--split test requires --subset all')
        print('WARNING: test is reserved for final evaluation only. Never select methods/hyperparameters based on test.')
    results=[];all_errors={}
    for model in args.models:
        r,e=evaluate(model,args);print(json.dumps(r,indent=2));results.append(r);all_errors[model]=e
    save_json(args.out,results)
    save_json(str(Path(args.out).with_suffix(''))+'_error_cases.json',all_errors)
if __name__=='__main__':main()
