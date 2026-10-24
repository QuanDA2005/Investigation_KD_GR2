"""Offline mathematical sanity tests; requires only numpy, scipy and torch."""
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F
from common import ndcg_at_k,recall_at_k,retrieval_eval
from importlib import import_module
from pathlib import Path

positives={'d1','d2'}
assert abs(recall_at_k(['d1','d3'],positives,k=2)-0.5)<1e-10
assert ndcg_at_k(['d1','d2'],positives,k=2)>ndcg_at_k(['d3','d1'],positives,k=2)
x=np.array([[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]],dtype=float)
q,_=np.linalg.qr(np.random.default_rng(3).normal(size=(3,3)))
def relation(v):
 v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
 return v@v.T
assert np.allclose(relation(x),relation(x@q),atol=1e-10)
t=torch.tensor([[0.8,0.2],[0.1,0.9]])
s=torch.tensor([[0.3,0.7],[0.7,0.3]],requires_grad=True)
loss=F.kl_div(F.log_softmax(s,dim=-1),F.softmax(t,dim=-1),reduction='batchmean')
loss.backward()
assert torch.isfinite(s.grad).all()
print('PASS: NDCG, Recall@k, cosine orthogonal invariance, teacher→student KL gradients')
