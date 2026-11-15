"""Fixed-width retrieval, matched loss controls, and held-out diagnostics."""
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    k: int = 10
    radius: int = 3
    top: int = 32
    epochs: int = 15
    batch: int = 16
    lr: float = .001
    temperature: float = .1
    kd_weight: float = 5.
    bonus: float = 3.
    benchmark: int = 40


@dataclass
class Panel:
    ids: torch.Tensor
    valid: torch.Tensor
    gold: torch.Tensor


def seed_list(value):
    seeds = [int(seed) for seed in value.split(",")]
    if len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        raise ValueError("Seeds must be unique integers in [0, 2^32)")
    return seeds


def rank(scores, k):
    return torch.from_numpy(np.argsort(-scores.detach().cpu().numpy(), axis=1, kind="stable")[:, :k].copy())


def fit_pca(docs):
    center = docs.mean(0)
    centered = docs - center
    _, basis = torch.linalg.eigh(centered.T @ centered)
    return center, basis.flip(1).contiguous()


def project(x, center, weight):
    return F.normalize((x - center) @ weight, dim=-1)


def candidates(scores, gold, top):
    rows = rank(scores, top).tolist()
    for row, relevant in zip(rows, gold, strict=True):
        row.extend(sorted(set(relevant).difference(row)))
    size = max(map(len, rows))
    ids = torch.zeros((len(rows), size), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    selected_gold = torch.zeros_like(valid)
    for i, (row, relevant) in enumerate(zip(rows, gold, strict=True)):
        ids[i, :len(row)] = torch.tensor(row)
        valid[i, :len(row)] = True
        selected_gold[i] = torch.isin(ids[i], torch.tensor(relevant)) & valid[i]
    return Panel(ids, valid, selected_gold)


def margin(scores, k, radius):
    return (scores[:, k-radius:k, None] - scores[:, None, k:k+radius]).flatten(1)


def gold_boundary(gold, k, radius):
    return (gold[:, k-radius:k, None] & ~gold[:, None, k:k+radius]).flatten(1)


def matched_mask(priority, eligible, count):
    ordered = torch.argsort(priority.masked_fill(~eligible, torch.inf), dim=1, stable=True)
    selection = torch.arange(priority.shape[1], device=priority.device)[None, :] < count
    return torch.zeros_like(eligible).scatter_(1, ordered, selection)


def boundary_masks(ref, pca, k, radius, seed):
    ref_margin = margin(ref, k, radius)
    eligible = ref_margin > 1e-7
    flip = eligible & (margin(pca, k, radius) <= 0)
    count = flip.sum(1, keepdim=True)
    close = matched_mask(ref_margin, eligible, count)
    generator = torch.Generator().manual_seed(seed)
    priority = torch.rand(ref_margin.shape, generator=generator).to(ref_margin.device)
    random = matched_mask(priority, eligible, count)
    return eligible, flip, close, random


def centered_mse(student, teacher, valid):
    residual = (student - teacher).masked_fill(~valid, 0)
    count = valid.sum(dim=1, keepdim=True)
    centered = (residual - residual.sum(dim=1, keepdim=True) / count).masked_fill(~valid, 0)
    return (centered.square().sum(dim=1, keepdim=True) / count).mean()


def kd_losses(score, target, valid, gold, config, weights, method):
    if method == "sft":
        return score.new_zeros(())
    if method in ("center", "mpnet_center"):
        return centered_mse(score, target, valid)
    if method == "score_kl":
        temperature = config.temperature
        student = (score / temperature).masked_fill(~valid, -torch.inf).log_softmax(1)
        teacher = (target / temperature).masked_fill(~valid, -torch.inf).log_softmax(1)
        difference = teacher.masked_fill(~valid, 0) - student.masked_fill(~valid, 0)
        return (teacher.exp() * difference).sum(1).mean() * temperature**2
    residual = score - target
    if method == "pos_margin":
        pairs = gold[:, :, None] & (valid & ~gold)[:, None, :]
        squared = (residual[:, :, None] - residual[:, None, :]).square()
        return (squared.masked_fill(~pairs, 0).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)).mean()
    squared = margin(residual, config.k, config.radius).square()
    return ((squared * weights).sum(1) / weights.sum(1).clamp_min(1)).mean()


def cuda_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_projection(docs, queries, panel, target, center, initial, weights, method, config, seed):
    device = docs.device
    shuffle = torch.Generator().manual_seed(seed)
    weight = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.AdamW([weight], lr=config.lr)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    cuda_sync(device)
    start = time.perf_counter()
    history = []
    initial_gradient = None
    for epoch in range(config.epochs):
        batches = torch.randperm(len(queries), generator=shuffle).split(config.batch)
        totals = torch.zeros(3, device=device)
        for batch_number, indexes in enumerate(batches):
            rows = indexes.to(device)
            q = project(queries[rows], center, weight)
            d = project(docs[panel.ids[rows]], center, weight)
            score = torch.einsum("bd,bnd->bn", q, d)
            valid, gold = panel.valid[rows], panel.gold[rows]
            logits = score / config.temperature
            ce = (logits.masked_fill(~valid, -torch.inf).logsumexp(1)
                  - logits.masked_fill(~gold, -torch.inf).logsumexp(1)).mean()
            kd = kd_losses(score, target[rows], valid, gold, config,
                           None if weights is None else weights[rows], method)
            loss = ce + config.kd_weight * kd
            if epoch == 0 and batch_number == 0:
                ce_grad = torch.autograd.grad(ce, weight, retain_graph=True)[0]
                kd_grad = (torch.autograd.grad(kd, weight, retain_graph=True)[0]
                           if kd.requires_grad else torch.zeros_like(ce_grad))
                ce_norm, kd_norm = float(ce_grad.norm()), float(kd_grad.norm())
                initial_gradient = {
                    "queries": len(rows), "ce_norm": ce_norm, "unweighted_kd_norm": kd_norm,
                    "weighted_kd_over_ce": config.kd_weight * kd_norm / ce_norm if ce_norm > 0 else None,
                    "cosine": float(F.cosine_similarity(ce_grad.flatten(), kd_grad.flatten(), dim=0))
                    if ce_norm > 0 and kd_norm > 0 else None,
                }
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += len(rows) * torch.stack([loss.detach(), ce.detach(), kd.detach()])
        values = (totals / len(queries)).tolist()
        if not np.isfinite(values).all() or not weight.isfinite().all():
            raise ValueError(f"Non-finite model or loss in {method}, epoch {epoch+1}")
        history.append(dict(zip(("loss", "ce", "kd"), values, strict=True)))
    cuda_sync(device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return weight.detach(), {
        "seconds": time.perf_counter() - start, "cuda_peak_allocated_bytes": peak,
        "cuda_peak_extra_bytes": None if peak is None else peak - baseline,
        "steps": len(batches) * config.epochs, "epoch": history, "last": history[-1],
        "initial_first_batch_gradient": initial_gradient,
    }


def evaluate(scores, reference, gold, k, radius, reference_ids=None):
    """Document-boundary fidelity and judged relevance have separate denominators."""
    proposed = rank(scores, k)
    ref = rank(reference, k + radius) if reference_ids is None else reference_ids
    discounts = 1 / np.log2(np.arange(2, k + 2))
    supported = margin(reference.gather(1, ref), k, radius) > 1e-7
    mistakes = margin(scores.gather(1, ref), k, radius) <= 0
    rows = []
    for i, (found, original, relevant) in enumerate(zip(proposed.tolist(), ref.tolist(), gold, strict=True)):
        original = original[:k]
        relevant = set(relevant)
        hits = relevant.intersection(found)
        was_retrieved = relevant.intersection(original)
        rows.append({
            "ndcg": sum(discounts[j] for j, doc in enumerate(found) if doc in relevant)
            / discounts[:min(k, len(relevant))].sum(),
            "recall": len(hits) / len(relevant), "hit": int(bool(hits)),
            "fidelity": len(set(original).intersection(found)) / k,
            "boundary_pairs": int(supported[i].sum()),
            "boundary_wrong": int((supported[i] & mistakes[i]).sum()),
            "gold": sorted(relevant), "lost_gold": sorted(was_retrieved - hits),
            "new_gold": sorted(hits - was_retrieved), "top": found,
        })
    return rows


def distribution(samples):
    return {f"p{q}_ms": float(np.percentile(samples, q)) for q in (50, 95)}


@torch.inference_mode()
def benchmark(docs, queries, transform, k, repeats):
    if repeats == 0:
        return None
    device = docs.device
    q_ms, score_ms, rank_ms, total_ms = [], [], [], []
    tie_break = np.arange(len(docs))
    for step in range(repeats + 8):
        query = queries[step % len(queries):step % len(queries) + 1]
        cuda_sync(device)
        t0 = time.perf_counter()
        if transform is not None:
            query = transform(query)
        cuda_sync(device)
        t1 = time.perf_counter()
        score = (query @ docs.T).cpu().numpy()[0]
        t2 = time.perf_counter()
        np.lexsort((tie_break, -score))[:k]
        t3 = time.perf_counter()
        if step >= 8:
            q_ms.append((t1 - t0) * 1000)
            score_ms.append((t2 - t1) * 1000)
            rank_ms.append((t3 - t2) * 1000)
            total_ms.append((t3 - t0) * 1000)
    return {"projection": distribution(q_ms), "scores_and_copy": distribution(score_ms),
            "sort": distribution(rank_ms), "exact_search": distribution(total_ms),
            "repeats": repeats, "index_bytes": docs.numel() * docs.element_size()}


def spectral_control(docs, fit, panel, center, pca):
    """Simple bounded diagonal relevance control in the same PCA subspace."""
    q = project(fit, center, pca)
    d = project(docs[panel.ids], center, pca)
    pos, neg = panel.gold, panel.valid & ~panel.gold
    pos_mean = (d * pos[..., None]).sum(1) / pos.sum(1, keepdim=True)
    neg_mean = (d * neg[..., None]).sum(1) / neg.sum(1, keepdim=True).clamp_min(1)
    has_neg = neg.any(1)
    if not has_neg.any():
        return pca
    signal = (q[has_neg] * (pos_mean - neg_mean)[has_neg]).mean(0)
    scaled = (signal - signal.mean()) / signal.std(unbiased=False).clamp_min(1e-8)
    return pca * (1 + .25 * scaled.tanh()).sqrt()


def prepare_boundary(docs, fit, fit_gold, center, pca, config, seed):
    ref_fit = fit @ docs.T
    panel = candidates(ref_fit, fit_gold, config.top)
    panel = Panel(*(x.to(docs.device) for x in (panel.ids, panel.valid, panel.gold)))
    target = ref_fit.gather(1, panel.ids)
    pca_q = project(fit, center, pca)
    pca_c = project(docs[panel.ids], center, pca)
    pca_scores = torch.einsum("bd,bnd->bn", pca_q, pca_c)
    eligible, flip, close, shuffled = boundary_masks(target, pca_scores, config.k, config.radius, seed)
    relevant_pairs = eligible & gold_boundary(panel.gold, config.k, config.radius)
    relevant_flip = relevant_pairs & flip
    relevant_close = matched_mask(margin(target, config.k, config.radius), relevant_pairs,
                                  relevant_flip.sum(1, keepdim=True))
    relevant_residual = matched_mask(-margin(pca_scores - target, config.k, config.radius).abs(),
                                     relevant_pairs, relevant_flip.sum(1, keepdim=True))
    masks = {"rank": close, "shuffle": shuffled, "flip": flip,
             "relevance_rank": relevant_close, "relevance_residual": relevant_residual,
             "relevance_flip": relevant_flip}
    audit = {"fit_queries": len(fit), "eligible_pairs": int(eligible.sum()),
             "pca_flips": int(flip.sum()), "queries_with_flip": int(flip.any(1).sum()),
             "eligible_gold_inside_pairs": int(relevant_pairs.sum()),
             "gold_inside_pca_flips": int(relevant_flip.sum()),
             "queries_with_gold_inside_flip": int(relevant_flip.any(1).sum()),
             "flip_rank_overlap": int((flip & close).sum()),
             "relevance_flip_rank_overlap": int((relevant_flip & relevant_close).sum()),
             "relevance_flip_residual_overlap": int((relevant_flip & relevant_residual).sum()),
             "queries_with_distinct_residual_masks": int((relevant_flip ^ relevant_residual).any(1).sum()),
             "queries_with_distinct_relevance_masks": int((relevant_flip ^ relevant_close).any(1).sum())}
    return panel, target, eligible, masks, audit


def run_width(docs, fit, test, fit_gold, test_gold, width, seed, config, external=None, pca_fit=None):
    if not 1 <= width < docs.shape[1]:
        raise ValueError(f"Width {width} must be in [1, {docs.shape[1] - 1}]")
    if not 1 <= config.radius <= config.k or not config.k + config.radius <= config.top <= len(docs):
        raise ValueError("Require 1 <= radius <= k and k + radius <= top <= documents")
    ref_test = (test @ docs.T).cpu()
    ref_order = rank(ref_test, config.k + config.radius)
    center, axes = fit_pca(docs.cpu()) if pca_fit is None else pca_fit
    center = center.to(docs.device)
    pca = axes[:, :width].to(docs.device)
    rng = torch.Generator().manual_seed(seed)
    random = torch.linalg.qr(torch.randn(docs.shape[1], width, generator=rng)).Q.to(docs.device)
    panel, target, eligible, masks, audit = prepare_boundary(docs, fit, fit_gold, center, pca, config, seed)
    learned = ("sft", "score_kl", "center", "pos_margin", "boundary", *masks)
    weights = {"pca": pca, "random": random,
               "svd_margin": spectral_control(docs, fit, panel, center, pca)}
    logs = {}
    if external is not None:
        learned += ("mpnet_center",)
    for arm in learned:
        target_arm = external[0].to(docs.device).gather(1, panel.ids) if arm == "mpnet_center" else target
        pair_weights = None
        if arm == "boundary" or arm in masks:
            pair_weights = eligible.to(target.dtype)
            if arm in masks:
                pair_weights = pair_weights + config.bonus * masks[arm]
        weights[arm], logs[arm] = train_projection(docs, fit, panel, target_arm, center, pca,
                                                    pair_weights, arm, config, seed)
    fixed_scores = {"full": ref_test}
    if external is not None:
        fixed_scores["mpnet"] = external[1].cpu()
    compressed = {"truncate": (lambda x: F.normalize(x[:, :width], dim=-1))}
    compressed.update({name: (lambda x, w=w: project(x, center, w)) for name, w in weights.items()})
    records = {name: evaluate(score, ref_test, test_gold, config.k, config.radius, ref_order)
               for name, score in fixed_scores.items()}
    timing = {"full": benchmark(docs, test, None, config.k, config.benchmark)}
    for name, transform in compressed.items():
        index = transform(docs)
        scores = (transform(test) @ index.T).cpu()
        records[name] = evaluate(scores, ref_test, test_gold, config.k, config.radius, ref_order)
        timing[name] = benchmark(index, test, transform, config.k, config.benchmark)
    return {
        "records": records, "weights": {name: x.cpu() for name, x in weights.items()},
        "center": center.cpu(), "train": logs, "timing": timing,
        "panel": audit
    }

