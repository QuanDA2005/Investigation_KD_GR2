"""Research objectives and paired accounting, independent of model loading."""
import numpy as np
import torch
import torch.nn.functional as F


def candidate_masks(layers=12, keep=8):
    if layers != 12 or keep != 8:
        raise ValueError('This protocol is locked to 12 -> 8 layers')
    masks = {'suffix': list(range(8)), 'prefix': list(range(4, 12)),
             'even': np.linspace(0, 11, 8).round().astype(int).tolist()}
    for start in (2, 4, 6):
        masks[f'window_{start}'] = [i for i in range(12) if i not in range(start, start + 4)]
    for offset in (0,):
        removed = {offset + 3 * i for i in range(4)}
        masks[f'spread_{offset}'] = [i for i in range(12) if i not in removed]
    masks['paired_edges'] = [i for i in range(12) if i not in (1, 3, 8, 10)]
    return masks


def validate_splits(fit, selector):
    for rows in (fit, selector):
        if not rows or len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Empty split or duplicate IDs')
        if any(r['label'] not in (0, 1, 2) for r in rows):
            raise ValueError('Labels must be canonical NLI 0,1,2')
    premises = lambda rows: {' '.join(r['premise'].lower().split()) for r in rows}
    if premises(fit) & premises(selector) or {r['id'] for r in fit} & {r['id'] for r in selector}:
        raise ValueError('Fit and selector overlap')


def prediction_report(reference, candidate, min_group=25):
    first = {r['id']: r for r in reference}
    second = {r['id']: r for r in candidate}
    if not first or len(first) != len(reference) or len(second) != len(candidate) or set(first) != set(second):
        raise ValueError('Prediction IDs must be unique and identical')
    ordered = [second[r['id']] for r in reference]
    for a, b in zip(reference, ordered):
        if any(a[k] != b[k] for k in ('label', 'premise_group', 'tokens', 'genre')):
            raise ValueError('Prediction metadata mismatch')
    labels = np.array([r['label'] for r in reference])
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError('Invalid labels')
    base = np.array([r['prediction'] for r in reference]) == labels
    good = np.array([r['prediction'] for r in ordered]) == labels
    if any(r['prediction'] not in (0, 1, 2) for r in reference + ordered):
        raise ValueError('Invalid predictions')
    groups = {}
    group_keys = np.array([f"label{r['label']}_long{int(r['tokens'] > 64)}" for r in reference])
    for group in sorted(set(group_keys)):
        mask = group_keys == group
        eligible = int((base & mask).sum())
        groups[group] = dict(n=int(mask.sum()), original_correct=eligible,
                             accuracy=float(good[mask].mean()),
                             retention=float(good[mask & base].mean()) if eligible else None)
    usable = [g['retention'] for g in groups.values() if g['original_correct'] >= min_group]
    losses = int((base & ~good).sum())
    fixes = int((~base & good).sum())
    return dict(n=len(labels), accuracy=float(good.mean()), reference_accuracy=float(base.mean()),
                accuracy_delta=float(good.mean() - base.mean()), lost_original_correct=losses,
                fixed_original_wrong=fixes, original_correct=int(base.sum()),
                lost_original_correct_rate=losses / int(base.sum()) if base.any() else None,
                worst_retention=min(usable) if usable else None, groups=groups)


def choose_candidate(records, accuracy_floor, criterion):
    candidates = [r for r in records if r['accuracy'] >= accuracy_floor]
    if criterion == 'retention':
        candidates = [r for r in candidates if r['worst_retention'] is not None]
        candidates.sort(key=lambda r: (-r['worst_retention'], -r['accuracy'], r['name']))
    elif criterion == 'accuracy':
        candidates.sort(key=lambda r: (-r['accuracy'], r['name']))
    else:
        raise ValueError('Unknown selection criterion')
    return candidates[0] if candidates else None


def recovery_loss(student, teacher, labels, weights, objective, strength=.5, temperature=2.):
    ce = F.cross_entropy(student.float(), labels, reduction='none')
    if objective == 'ce':
        return ce.mean(), torch.zeros((), device=student.device)
    if objective == 'group_ce':
        return (weights * ce).mean(), torch.zeros((), device=student.device)
    if objective not in ('kd', 'retain', 'gated_kd') or teacher is None:
        raise ValueError('KD objective requires teacher logits')
    teacher = teacher.detach().float()
    kl = F.kl_div(F.log_softmax(student.float() / temperature, dim=-1),
                  F.softmax(teacher / temperature, dim=-1), reduction='none').sum(-1) * temperature ** 2
    if objective in ('retain', 'gated_kd'):
        kl = kl * (teacher.argmax(-1) == labels).float()
    if objective == 'retain':
        kl = kl * weights
    extra = kl.mean()
    return ce.mean() + strength * extra, extra
