"""Small, testable primitives for evidence-driven retrieval KD experiments.

Teacher reliability in the candidate set is NOT an estimate of global teacher
correctness. Gradient projection is a one-sided PCGrad-inspired baseline.
"""
import math
import torch
import torch.nn.functional as F


def reliable_weights(teacher_logits, positives, mode='selective', margin_scale=2.0):
    """Return row KD weights and teacher positive-vs-hardest-negative margins.

    logits: [B,C]; positives: [B] column indices. Teacher logits MUST be
    detached. The margins are measured in logit units (already / temperature).
    """
    if teacher_logits.ndim != 2 or positives.ndim != 1:
        raise ValueError('Expected teacher_logits [B,C] and positives [B]')
    b, c = teacher_logits.shape
    if c < 2 or positives.numel() != b or not (positives >= 0).all() or not (positives < c).all():
        raise ValueError('Invalid candidate set / positives')
    logits = teacher_logits.detach()
    positive_scores = logits.gather(1, positives[:, None]).squeeze(1)
    negative_scores = logits.scatter(1, positives[:, None], float('-inf')).max(dim=1).values
    margins = positive_scores - negative_scores
    if mode == 'full':
        weights = torch.ones_like(margins)
    elif mode == 'selective':
        if margin_scale <= 0:
            raise ValueError('margin_scale must be positive')
        # Ground-truth positives from fit only. Do not backprop through the gate.
        weights = (margins / margin_scale).clamp(min=0.0, max=1.0)
    else:
        raise ValueError('mode must be full or selective')
    return weights.detach(), margins.detach()


def weighted_kd_kl(student_logits, teacher_logits, weights):
    """KL(teacher || student) over candidate docs, weighted per query.

    Zero weights return differentiable zero. No T^2 factor, matching prior
    score_kd pilot; do not silently change temperature scaling in controls.
    """
    if student_logits.shape != teacher_logits.shape or weights.numel() != student_logits.shape[0]:
        raise ValueError('Inconsistent shapes')
    teacher_probs = F.softmax(teacher_logits.detach(), dim=-1)
    row_kl = (teacher_probs * (torch.log(teacher_probs.clamp_min(1e-12)) -
                               F.log_softmax(student_logits, dim=-1))).sum(dim=-1)
    return (row_kl * weights).sum() / weights.sum().clamp(min=1.0)


def known_other_positive_mask(qids, doc_ids, qrels, device):
    """Mask OTHER known positives from negatives; chosen positive at row i stays.

    First B documents correspond to the chosen positive of B queries.
    Some unjudged relevant docs may still be false negatives (SciFact caveat).
    """
    b = len(qids)
    if len(doc_ids) < b:
        raise ValueError('Need at least one positive document per query')
    mask = torch.zeros((b, len(doc_ids)), dtype=torch.bool, device=device)
    for i, qid in enumerate(qids):
        for j, did in enumerate(doc_ids):
            if j != i and did in qrels[qid]:
                mask[i, j] = True
    return mask


def gradients_info(g_supervised, g_kd, epsilon=1e-12):
    """Gradients of supervised and *weighted* KD objectives, per parameter."""
    dot = 0.0; ns = 0.0; nk = 0.0
    for gs, gk in zip(g_supervised, g_kd):
        if gs is not None:
            ns += float((gs.detach() ** 2).sum().item())
        if gk is not None:
            nk += float((gk.detach() ** 2).sum().item())
        if gs is not None and gk is not None:
            dot += float((gs.detach() * gk.detach()).sum().item())
    cosine = dot / max(math.sqrt(ns * nk), epsilon)
    return {'dot': dot, 'cosine': cosine, 'supervised_norm': math.sqrt(ns),
            'weighted_kd_norm': math.sqrt(nk),
            'weighted_kd_to_supervised_ratio': math.sqrt(nk) / max(math.sqrt(ns),epsilon)}


def one_sided_projection(g_supervised, g_kd, epsilon=1e-12):
    """One-sided PCGrad-like projection: protect supervised descent.

    If <g_sup,g_kd> < 0, replace g_kd with g_kd -
    (<g_sup,g_kd>/||g_sup||^2)*g_sup. Return g_sup + corrected_g_kd.
    This is NOT full PCGrad and not an original research contribution.
    """
    info = gradients_info(g_supervised, g_kd, epsilon)
    norm_sq = info['supervised_norm'] ** 2
    coeff = min(0.0, info['dot'] / (norm_sq + epsilon)) if norm_sq > epsilon else 0.0
    combined=[]
    for gs, gk in zip(g_supervised, g_kd):
        if gs is None and gk is None:
            combined.append(None)
            continue
        base = torch.zeros_like(gk) if gs is None else gs.detach()
        kd = torch.zeros_like(gs) if gk is None else gk.detach()
        combined.append(base + kd - coeff * base)
    info['projection_applied'] = bool(coeff < 0)
    info['projection_coefficient'] = coeff
    return combined, info
