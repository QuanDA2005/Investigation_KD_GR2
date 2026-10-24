"""Shared BEIR SciFact utilities. Download uses source URL documented by BEIR. No evaluation metrics are hardcoded."""
import csv, json, random, urllib.request, zipfile
from pathlib import Path
import numpy as np

BEIR_URL = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip'

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_dataset(root='data', download=False):
    root=Path(root)
    folder=root/'scifact'
    if not (folder/'corpus.jsonl').exists():
        if not download: raise FileNotFoundError(f'{folder}/corpus.jsonl missing. Run with --download.')
        root.mkdir(parents=True,exist_ok=True)
        archive=root/'scifact.zip'
        if not archive.exists():
            print('Downloading SciFact from official BEIR mirror:',BEIR_URL)
            urllib.request.urlretrieve(BEIR_URL,archive)
        # Guard against zip-slip on externally provided archive
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                dest=(root/member.filename).resolve()
                if root.resolve() not in dest.parents and dest!=root.resolve():
                    raise ValueError('Unsafe zip path '+member.filename)
            z.extractall(root)
    return folder

def read_jsonl(path):
    with Path(path).open(encoding='utf8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

# Our own SHA256 query-ID split: fit if hash mod 5 != 0; dev if == 0.
# NOT SciFact's official dev split and NOT a paper method.
def load_scifact(root='data',split='train',download=False,limit_queries=0,subset='all'):
    folder=get_dataset(root,download)
    docs={v['_id']:(v.get('title','')+' '+v.get('text','')).strip() for v in read_jsonl(folder/'corpus.jsonl')}
    queries={v['_id']:v['text'] for v in read_jsonl(folder/'queries.jsonl')}
    qrels={}
    path=folder/'qrels'/f'{split}.tsv'
    if not path.exists():raise FileNotFoundError(f'{path}; available: {[p.name for p in (folder/"qrels").glob("*.tsv")]}')
    with path.open(encoding='utf8') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if int(row['score'])>0 and row['query-id'] in queries and row['corpus-id'] in docs:
                qrels.setdefault(row['query-id'],set()).add(row['corpus-id'])
    ids=sorted(qrels)
    if split=='train' and subset!='all':
        import hashlib
        if subset not in ('fit','dev'): raise ValueError('subset must be all/fit/dev')
        ids=[qid for qid in ids if ((int(hashlib.sha256(qid.encode()).hexdigest()[:8],16)%5)!=0)==(subset=='fit')]
    elif subset!='all': raise ValueError('subset split supported only for train qrels')
    if limit_queries>0:ids=ids[:limit_queries]
    return docs,{k:queries[k] for k in ids},{k:qrels[k] for k in ids}

# DCG/nDCG: Jarvelin & Kekalainen (2002), standard ranking metric; binary relevance here.
# https://doi.org/10.1145/582415.582418
# SciFact via BEIR: https://arxiv.org/abs/2104.08663
# This simple NumPy implementation is OUR code, not copied from those papers.
def ndcg_at_k(ranked,positive,k=10):
    import math
    dcg=sum((1/math.log2(i+2)) for i,did in enumerate(ranked[:k]) if did in positive)
    ideal=sum(1/math.log2(i+2) for i in range(min(len(positive),k)))
    return dcg/ideal if ideal else 0.0

# Recall@k is a standard retrieval metric; in this code it is (#relevant retrieved) / (#relevant).
# https://arxiv.org/abs/2104.08663 (BEIR evaluation context)
def recall_at_k(ranked,positive,k=10):
    return len(set(ranked[:k]) & set(positive))/len(positive) if positive else 0.0

def retrieval_eval(corpus_vectors,query_vectors,doc_ids,query_ids,qrels,k=10,return_errors=False):
    # vectors must have been independently L2-normalized by same model
    similarity=np.asarray(query_vectors,dtype=np.float32) @ np.asarray(corpus_vectors,dtype=np.float32).T
    results=[]; errors=[]
    for i,qid in enumerate(query_ids):
        scores=similarity[i]; upto=min(len(doc_ids),k)
        idx=np.argpartition(-scores,upto-1)[:upto]
        idx=idx[np.argsort(-scores[idx])]
        ranked=[doc_ids[j] for j in idx]
        results.append((ndcg_at_k(ranked,qrels[qid],k),recall_at_k(ranked,qrels[qid],k)))
        if return_errors: errors.append({'query_id':qid,'top10':ranked,'positive_ids':sorted(qrels[qid]),'ndcg10':results[-1][0]})
    return {'ndcg@10':float(np.mean([x[0] for x in results])),'recall@10':float(np.mean([x[1] for x in results])),'n_queries':len(query_ids)},errors

def save_json(out,obj):
    p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf8')
