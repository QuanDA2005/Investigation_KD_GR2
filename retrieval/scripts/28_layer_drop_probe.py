"""UNTRAINED layer-drop feasibility probe on MiniLM/BERT encoders (custom dev).

Not structured-pruning research yet: simply removes Transformer blocks from
an already pretrained model, evaluates quality and encoding time. It does not
fine-tune/recover after pruning and does not provide on-device latency.
"""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from common import load_scifact,retrieval_eval,save_json


def get_encoder_layers(model):
    # Supports common BertModel / DistilBERT backbones, rejects unknown ones.
    backbone=model[0].auto_model
    if hasattr(backbone,'encoder') and hasattr(backbone.encoder,'layer'):
        return backbone,backbone.encoder,'layer'
    if hasattr(backbone,'transformer') and hasattr(backbone.transformer,'layer'):
        return backbone,backbone.transformer,'layer'
    raise TypeError(f'Unsupported backbone {type(backbone)}; do not silently prune unknown architecture')


def set_encoder_layers(backbone,container,attribute,full_layers,keep,policy):
    if not 1<=keep<=len(full_layers):raise ValueError('Invalid keep depth')
    if policy=='keep_first':chosen=full_layers[:keep]
    elif policy=='keep_last':chosen=full_layers[-keep:]
    else:raise ValueError('Invalid drop policy')
    setattr(container,attribute,torch.nn.ModuleList(chosen))
    if hasattr(backbone.config,'num_hidden_layers'):backbone.config.num_hidden_layers=keep
    if hasattr(backbone.config,'n_layers'):backbone.config.n_layers=keep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--data',default='data')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--keep',nargs='+',type=int,default=[6,5,4,3])
    p.add_argument('--policies',nargs='+',choices=['keep_first','keep_last'],default=['keep_first','keep_last'])
    p.add_argument('--out',default='results/extended/layer_drop_probe.json')
    a=p.parse_args()
    docs,queries,qrels=load_scifact(a.data,split='train',subset='dev',limit_queries=0)
    ids=sorted(docs);qids=sorted(queries)
    results=[]
    for keep in sorted(set(a.keep),reverse=True):
        for policy in a.policies:
            model=SentenceTransformer(a.model,device=a.device)
            backbone,container,attr=get_encoder_layers(model)
            full_layers=list(getattr(container,attr));original_depth=len(full_layers)
            if keep>original_depth:raise ValueError(f'Keep {keep} exceeds {original_depth}')
            if keep==original_depth and policy=='keep_last':
                del model,backbone,container
                continue  # Avoid duplicating the full-depth baseline
            set_encoder_layers(backbone,container,attr,full_layers,keep,policy)
            model.eval()
            params=sum(p.numel() for p in model.parameters())
            def encode(texts):
                t0=time.perf_counter()
                v=model.encode(texts,batch_size=a.batch,normalize_embeddings=True,
                               convert_to_numpy=True,show_progress_bar=False).astype('float32')
                if a.device.startswith('cuda'):torch.cuda.synchronize()
                return v,time.perf_counter()-t0
            qvec,tq=encode([queries[x] for x in qids]);dvec,td=encode([docs[x] for x in ids])
            metrics,_=retrieval_eval(dvec,qvec,ids,qids,qrels)
            row={'policy':policy,'layers_kept':keep,'original_layers':original_depth,
                 'parameters_remaining':params,'query_encode_total_seconds':tq,
                 'doc_encode_total_seconds':td,**metrics}
            results.append(row);print(row,flush=True)
            del model,backbone,container
            if torch.cuda.is_available():torch.cuda.empty_cache()
    save_json(a.out,{'model':a.model,'split':'SciFact train/custom dev; 169 queries',
        'hardware_device':a.device,'results':results,
        'warning':'Naive depth truncation; no recovery fine-tuning, no true edge benchmark, no token/quality claims beyond custom dev. Separate checkpoint reload includes model load overhead not timed.'})

if __name__=='__main__':main()
