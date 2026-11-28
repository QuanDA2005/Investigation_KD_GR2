import hashlib
import numpy as np
import torch
import torch.nn.functional as F

CANONICAL = ['contradiction', 'entailment', 'neutral']


def canonical_order(id2label):
    mapping = {str(v).lower(): int(k) for k, v in id2label.items()}
    if set(mapping) != set(CANONICAL):
        raise ValueError('Ambiguous labels: explicit contradiction/entailment/neutral mapping required')
    return [mapping[name] for name in CANONICAL]


def group_split(premise):
    normalized = ' '.join(premise.lower().split())
    bucket = int(hashlib.sha256(normalized.encode()).hexdigest()[:8], 16) % 10
    return 'fit' if bucket < 8 else 'selector_val' if bucket == 8 else 'dev'


def gold_margin(logits, labels):
    values = np.asarray(logits, dtype=np.float64)
    idx = np.arange(len(labels)); gold = values[idx, labels]
    other = values.copy(); other[idx, labels] = -np.inf
    return gold - other.max(axis=1)


def probabilities(logits):
    z = np.asarray(logits, dtype=np.float64)
    exp = np.exp(z-z.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)


def js_divergence(first, second):
    p=probabilities(first);q=probabilities(second);m=(p+q)/2
    return .5*(p*np.log(np.maximum(p,1e-30)/np.maximum(m,1e-30))).sum(-1)+.5*(q*np.log(np.maximum(q,1e-30)/np.maximum(m,1e-30))).sum(-1)


def select_subset(scores, labels, lengths, eligible, k, seed):
    scores=np.asarray(scores);labels=np.asarray(labels);lengths=np.asarray(lengths);eligible=np.asarray(eligible,bool)
    if not (len(scores)==len(labels)==len(lengths)==len(eligible)):raise ValueError('Array size mismatch')
    if not np.isfinite(scores).all():raise ValueError('Nonfinite selection score')
    if k<1 or eligible.sum()<k:raise ValueError(f'Need {k} eligible examples, got {eligible.sum()}')
    groups={}
    for i in np.flatnonzero(eligible):groups.setdefault((int(labels[i]),int(lengths[i]>64)),[]).append(i)
    keys=sorted(groups);exact=np.array([len(groups[key])*k/eligible.sum() for key in keys])
    quota=np.floor(exact).astype(int)
    for pos in sorted(range(len(keys)),key=lambda j:(-(exact[j]-quota[j]),keys[j]))[:k-quota.sum()]:quota[pos]+=1
    rng=np.random.default_rng(seed);tie=rng.random(len(scores));selected=[]
    for key,n in zip(keys,quota):
        indices=groups[key]
        selected.extend(sorted(indices,key=lambda i:(-scores[i],tie[i],i))[:n])
    assert len(selected)==k
    return np.array(sorted(selected),dtype=np.int64)


def kd_loss(student, teacher, temperature):
    return F.kl_div(F.log_softmax(student/temperature,dim=-1),F.softmax(teacher.detach()/temperature,dim=-1),reduction='none').sum(-1)*temperature**2


def prune_layers(model, depth, rule):
    original=len(model.roberta.encoder.layer)
    if depth<1 or depth>original:raise ValueError('Invalid depth')
    if rule=='suffix':keep=list(range(depth))
    elif rule=='even':keep=np.linspace(0,original-1,depth).round().astype(int).tolist()
    else:raise ValueError('Unknown layer rule')
    model.roberta.encoder.layer=torch.nn.ModuleList([model.roberta.encoder.layer[i] for i in keep])
    model.config.num_hidden_layers=depth
    model.config.gr2_retained_original_layers=keep
    return keep
