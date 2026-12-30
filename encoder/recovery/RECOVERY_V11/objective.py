import torch
from torch.nn import functional as fn
from design import ARMS
def losses(arm,logits,y,t,h,h12,h8,h0,weights):
    """FP32 losses. Cross-entropy and KD remain active on all rows except CE-only."""
    if arm not in ARMS:raise ValueError(arm)
    z=logits.float();h=h.float()
    ce=fn.cross_entropy(z,y)
    kl=4*fn.kl_div(fn.log_softmax(z/2,-1),fn.softmax(t.detach().float()/2,-1),reduction='none').sum(1).mean()
    zero=z.new_zeros(())
    teach=hold=zero
    if arm in ('fit12','fit8'):
        teach=(1-fn.cosine_similarity(h,(h12 if arm=='fit12' else h8).detach().float())).mean()
    if arm in ('repair','repair_guard','permuted_guard','swap_guard','full_guard'):
        w=weights[:,2 if arm=='permuted_guard' else 0].detach()
        target=h12 if arm=='full_guard' else h8
        teach=((1-fn.cosine_similarity(h,target.detach().float()))*w).mean()
    if arm in ('guard_only','repair_guard','permuted_guard','swap_guard','full_guard'):
        hold=((1-fn.cosine_similarity(h,h0.detach().float()))*weights[:,1].detach()).mean()
    loss=ce if arm=='ce_more' else ce+.5*kl+.5*teach+.25*hold
    return loss,torch.stack((loss,ce,kl,teach,hold)).detach()
def selftest():
    torch.manual_seed(11)
    y=torch.tensor([0,1,2,1])
    w=torch.tensor([[2.,0,0],[0,1.,0],[0,0,2.],[0,1.,0]])
    fixed=[torch.randn(4,k,requires_grad=True) for k in (3,9,9,9)]
    t,f,e,o=fixed
    for arm in ARMS:
        z=torch.randn(4,3,requires_grad=True);h=torch.randn(4,9,requires_grad=True)
        loss,_=losses(arm,z,y,t,h,f,e,o,w);loss.backward()
        assert torch.isfinite(loss) and all(v.grad is None for v in fixed)
        grad=(z.softmax(1)-fn.one_hot(y,3))/4
        if arm!='ce_more':grad=grad+((z/2).softmax(1)-(t/2).softmax(1))/4
        torch.testing.assert_close(z.grad,grad)
        mask=dict(ce_more=[],kd_more=[],fit12=[0,1,2,3],fit8=[0,1,2,3],repair=[0],guard_only=[1,3],repair_guard=[0,1,3],permuted_guard=[1,2,3],swap_guard=[0,1,3],full_guard=[0,1,3])[arm]
        active=[] if h.grad is None else (h.grad.abs().sum(1)>1e-8).nonzero().flatten().tolist()
        assert active==mask,(arm,active)
    print('PASS: CE/KD derivative, all auxiliary masks and frozen targets',flush=True)
