"""READ-ONLY gradients diagnostic on a real SciFact FIT batch.

Replicates the current loss formulas from scripts/02_train.py to measure
||grad Lsup||, ||lambda * grad Lkd|| and gradient cosine similarity.
No optimizer.step(), no checkpoint save, no model update.
"""
import argparse
import json
import random
from pathlib import Path
import math


def encode_trainable(model, texts, device):
    import torch
    import torch.nn.functional as F
    tokens = model.tokenize(texts)
    tokens = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tokens.items()}
    return F.normalize(model(tokens)['sentence_embedding'], p=2, dim=-1)


def stats_grad(grads):
    s = 0.0
    count = 0
    for g in grads:
        if g is not None:
            s += float(g.detach().float().square().sum().item())
            count += g.numel()
    return math.sqrt(s), count


def grads_cosine(g1, g2):
    dot = s1 = s2 = 0.0
    for a, b in zip(g1, g2):
        if a is None or b is None:
            continue
        x, y = a.detach().float(), b.detach().float()
        dot += float((x * y).sum().item())
        s1 += float(x.square().sum().item())
        s2 += float(y.square().sum().item())
    return dot / math.sqrt(s1 * s2) if s1 > 0 and s2 > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method', choices=['score_kd', 'relation_kd', 'output_mse'], required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--teacher', default='sentence-transformers/all-mpnet-base-v2')
    ap.add_argument('--data', default='data')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--kd-weight', type=float, default=0.5)
    ap.add_argument('--temperature', type=float, default=0.1)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    if args.batch < 2 or args.temperature <= 0:
        ap.error('--batch >= 2 and --temperature > 0 required')
    if not (Path(args.checkpoint) / 'modules.json').exists():
        raise FileNotFoundError('Cannot find student checkpoint: ' + args.checkpoint)
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from common import load_scifact, seed_everything
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available; pass --device cpu if necessary')
    seed_everything(args.seed)
    docs, queries, qrels = load_scifact(args.data, split='train', subset='fit')
    pairs = [(q, sorted(rels)[0]) for q, rels in sorted(qrels.items()) if rels]
    rng = random.Random(args.seed)
    chosen, seen_docs, seen_queries = [], set(), set()
    for _ in range(args.batch * 100):
        q, d = pairs[rng.randrange(len(pairs))]
        if q not in seen_queries and d not in seen_docs:
            chosen.append((q,d)); seen_queries.add(q); seen_docs.add(d)
        if len(chosen) == args.batch: break
    if len(chosen) != args.batch:
        raise RuntimeError('Insufficient distinct positive docs for batch')
    a, b = [queries[q] for q, _ in chosen], [docs[d] for _, d in chosen]
    student = SentenceTransformer(args.checkpoint, device=args.device)
    teacher = SentenceTransformer(args.teacher, device=args.device)
    student.train(); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    student.zero_grad(set_to_none=True)
    trainable = [(name, p) for name, p in student.named_parameters() if p.requires_grad]
    names, params = zip(*trainable)
    sq, sd = encode_trainable(student, a, args.device), encode_trainable(student, b, args.device)
    score = sq @ sd.T / args.temperature
    gold = torch.arange(args.batch, device=args.device)
    sup = F.cross_entropy(score, gold)
    with torch.no_grad():
        tq, td = encode_trainable(teacher, a, args.device), encode_trainable(teacher, b, args.device)
        t_score = tq @ td.T / args.temperature
    if args.method == 'score_kd':
        kd = F.kl_div(F.log_softmax(score, dim=-1), F.softmax(t_score, dim=-1), reduction='batchmean')
    elif args.method == 'relation_kd':
        kd = .5 * (F.mse_loss(sq @ sq.T, tq @ tq.T) + F.mse_loss(sd @ sd.T, td @ td.T))
    else:
        if sq.shape[-1] != tq.shape[-1]:
            raise ValueError('output_mse requires projection to teacher dimension')
        kd = .5 * (F.mse_loss(sq, tq) + F.mse_loss(sd, td))

    # Exact same forward graph; no optimizer step.
    gs = torch.autograd.grad(sup, params, retain_graph=True, allow_unused=True)
    gk = torch.autograd.grad(kd, params, retain_graph=False, allow_unused=True)
    scaled = tuple(g * args.kd_weight if g is not None else None for g in gk)
    n_sup, _ = stats_grad(gs); n_kd, _ = stats_grad(scaled)
    groups = {}
    for label, mask in (
        ('base_encoder', [not ('kd_projection' in n) for n in names]),
        ('projection_head', [('kd_projection' in n) for n in names]),
    ):
        if not any(mask): continue
        sup_gr = [v for m, v in zip(mask, gs) if m]
        kd_gr = [v for m, v in zip(mask, scaled) if m]
        sn, _ = stats_grad(sup_gr); kn, _ = stats_grad(kd_gr)
        groups[label] = {'supervised_grad_norm': sn, 'weighted_kd_grad_norm': kn,
                         'kd_to_supervised_grad_norm_ratio': kn / sn if sn else None,
                         'gradient_cosine': grads_cosine(sup_gr, kd_gr)}
    record = {
        'method': args.method, 'checkpoint': args.checkpoint, 'teacher': args.teacher,
        'batch': args.batch, 'seed': args.seed,
        'fit_pairs': len(pairs), 'sample_pair_ids': chosen,
        'loss_supervised': float(sup.item()), 'loss_kd': float(kd.item()),
        'lambda': args.kd_weight, 'loss_total': float((sup + args.kd_weight * kd).item()),
        'supervised_gradient_norm': n_sup, 'weighted_kd_gradient_norm': n_kd,
        'kd_to_supervised_gradient_norm_ratio': n_kd/n_sup if n_sup else None,
        'gradient_cosine': grads_cosine(gs, scaled),
        'parameter_group_metrics': groups,
        'note': 'Diagnostic of one fixed FIT batch at one checkpoint; no parameter updates. Ratios are not statistical evidence or direct retrieval gains.'
    }
    default = 'results/D08_GRAD_' + args.method
    output = Path(args.out or default)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix('.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [f'# Kiểm tra gradient — {args.method}', '',
             '- Không optimizer step, không cập nhật trọng số.',
             f"- Batch từ SciFact fit: {args.batch} cặp",
             f"- Supervised loss: {record['loss_supervised']:.9g}",
             f"- KD loss: {record['loss_kd']:.9g}",
             f"- λ: {args.kd_weight:g}",
             f"- ||∇ Lsup||: {n_sup:.9g}",
             f"- ||λ ∇ Lkd||: {n_kd:.9g}",
             f"- Tỷ lệ ||λ∇Lkd|| / ||∇Lsup||: {record['kd_to_supervised_gradient_norm_ratio']}",
             f"- Cosine giữa hai gradient: {record['gradient_cosine']}", '',
             '## Theo nhóm tham số', '']
    for k, v in groups.items():
        lines += [f"- {k}: ||sup||={v['supervised_grad_norm']:.9g}; ||weighted KD||={v['weighted_kd_grad_norm']:.9g}; ratio={v['kd_to_supervised_grad_norm_ratio']}; cosine={v['gradient_cosine']}"]
    lines += ['', 'Đây chỉ là phép đo gradient trên một batch tại một checkpoint; không suy ra chất lượng retrieval hoặc độ mới phương pháp.']
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n[AUDIT 2] METHOD:', args.method)
    print('Lsup:', record['loss_supervised'], 'Lkd:', record['loss_kd'])
    print('||grad Lsup||:', n_sup)
    print('||lambda grad Lkd||:', n_kd)
    print('norm ratio:', record['kd_to_supervised_gradient_norm_ratio'])
    print('gradient cosine:', record['gradient_cosine'])
    for key, value in groups.items(): print('group:', key, value)
    print('Saved:', output.with_suffix('.json'), output.with_suffix('.md'))


if __name__ == '__main__':
    main()
