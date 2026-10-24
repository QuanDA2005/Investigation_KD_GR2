"""Run without downloading any model: python scripts/00_test_math.py"""
import numpy as np
from common import ndcg_at_k,recall_at_k,retrieval_eval

def main():
    a=np.array([[3.,4.],[2.,0.]]);norm=a/np.linalg.norm(a,axis=1,keepdims=True)
    assert np.allclose(np.linalg.norm(norm,axis=1),1)
    assert abs(ndcg_at_k(['d1','d2'],{'d1'},10)-1)<1e-12
    assert abs(recall_at_k(['d2','d1'],{'d1'},1))<1e-12
    docs=np.array([[1.,0.],[0.,1.]],dtype=np.float32)
    qs=np.array([[1.,0.]],dtype=np.float32)
    vals,rows=retrieval_eval(docs,qs,['d1','d2'],['q1'],{'q1':{'d1'}},return_errors=True)
    assert vals['ndcg@10']==1 and vals['recall@10']==1
    # Relations unchanged under orthogonal transforms, absolute coordinates change
    q=np.array([[0.,-1.],[1.,0.]])
    assert np.allclose(norm@norm.T,(norm@q)@(norm@q).T)
    print('PASS: cosine normalization, nDCG, recall, symmetric geometry invariance')
    print('Toy result (NOT a research result):',vals)
if __name__=='__main__':main()
