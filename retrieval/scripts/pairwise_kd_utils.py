"""Small differentiable pairwise teacher preference loss, not a novel KD method."""
import torch
import torch.nn.functional as F


def pairwise_teacher_loss(student_logits, teacher_logits, positives, weights, forbidden=None):
    """Teacher pair preference on identical candidate sets.

    Each query's labeled positive is compared to each allowed other candidate.
    Target = sigmoid(teacher_pos - teacher_neg), prediction = student_pos -
    student_neg. Logits are *already* temperature scaled by the caller.
    No gradient goes to teacher or teacher-derived row weights.
    """
    if student_logits.ndim!=2 or student_logits.shape!=teacher_logits.shape:
        raise ValueError('Student/teacher logits must share shape [B,C]')
    b,c=student_logits.shape
    if positives.shape!=(b,) or weights.shape!=(b,) or c<2:
        raise ValueError('Invalid positives/weights/candidates')
    if not bool(((positives>=0)&(positives<c)).all()):raise ValueError('Positive index out of range')
    if forbidden is None:forbidden=torch.zeros_like(student_logits,dtype=torch.bool)
    if forbidden.shape!=student_logits.shape or forbidden.dtype!=torch.bool:
        raise ValueError('forbidden must be bool [B,C]')
    cols=torch.arange(c,device=student_logits.device)[None,:]
    valid=(cols!=positives[:,None]) & (~forbidden)
    s_pos=student_logits.gather(1,positives[:,None])
    t_pos=teacher_logits.detach().gather(1,positives[:,None])
    s_pair=s_pos-student_logits
    t_pair=t_pos-teacher_logits.detach()
    target=torch.sigmoid(t_pair).detach()
    each=F.binary_cross_entropy_with_logits(s_pair,target,reduction='none')
    mask=valid.to(each.dtype)*weights.detach().clamp_min(0)[:,None]
    return (each*mask).sum()/mask.sum().clamp_min(1.0)
