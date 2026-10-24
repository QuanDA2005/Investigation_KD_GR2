"""Inspect each SentenceTransformer module and downstream retrieval for three example texts.
First execution downloads the official pretrained checkpoint. No training, no SciFact data.
Paper background: SBERT 2019, https://aclanthology.org/D19-1410/
"""
import argparse,numpy as np
from sentence_transformers import SentenceTransformer
from trace_utils import section,model_forward_details,explain

Q='How does knowledge distillation help small neural models?'
DOCS=[
    'Knowledge distillation transfers information from a teacher neural network to a smaller student.',
    'Semantic search compares sentence embeddings using similarity scores.',
    'The weather tomorrow might be rainy.'
]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=p.parse_args()
    section('A','DOWNLOAD / LOAD PRETRAINED EMBEDDING MODEL','This model was already pretrained by its authors; do NOT train')
    print('  Model ID:',args.model,'device:',args.device)
    m=SentenceTransformer(args.model,device=args.device)
    print('  modules:')
    for name,module in m.named_children():print('    ',name,module.__class__.__name__)
    print('  embedding dim =',m.get_sentence_embedding_dimension())
    print('  parameters =',sum(p.numel() for p in m.parameters()))
    qemb=model_forward_details(m,Q,args.device)
    section('B','DOCUMENT ENCODINGS','Same weights, encode three documents independently')
    demb=m.encode(DOCS,normalize_embeddings=False,convert_to_numpy=True,show_progress_bar=False)
    explain('documents embedding',demb,max_items=7)
    section('C','COSINE SIMILARITY / RETRIEVAL','Normalize q and documents then dot product; no labels used in inference')
    a=qemb/np.maximum(np.linalg.norm(qemb,axis=1,keepdims=True),1e-12)
    b=demb/np.maximum(np.linalg.norm(demb,axis=1,keepdims=True),1e-12)
    scores=(a@b.T)[0]
    explain('cosine scores [3 documents]',scores,max_items=3)
    print('  ranking indices:',np.argsort(-scores).tolist())
    for idx in np.argsort(-scores):print(f'    top document: idx={idx} score={scores[idx]:.4f} text={DOCS[idx]}')
    print('  No loss, no backward, no optimization; frozen forward only.')
    print('  Paper context: Sentence-BERT (2019) https://aclanthology.org/D19-1410/')
if __name__=='__main__':main()
