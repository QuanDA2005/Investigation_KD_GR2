"""Paired teacher/student analysis for existing fit caches or held-out predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def inside(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Path outside experiment folder: {path}')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def audit(labels, groups, reference, candidate):
    if not len(labels) or any(z.shape != (len(labels), 3) or not np.isfinite(z).all()
                              for z in (reference, candidate)):
        raise ValueError('Expected finite paired NLI logits with shape [N, 3]')
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError('Unexpected NLI labels')
    ref_ok = reference.argmax(axis=1) == labels
    candidate_ok = candidate.argmax(axis=1) == labels
    delta = candidate_ok.astype(int) - ref_ok.astype(int)
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(2026)
    boot = np.empty(2000)
    for index in range(len(boot)):
        sampled = rng.integers(len(counts), size=len(counts))
        boot[index] = sums[sampled].sum() / counts[sampled].sum()

    def gold_prob(logits):
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp[np.arange(len(labels)), labels] / exp.sum(axis=1)

    return dict(n=len(labels), premise_groups=len(counts), reference_accuracy=float(ref_ok.mean()),
                candidate_accuracy=float(candidate_ok.mean()), both_correct=int((ref_ok & candidate_ok).sum()),
                candidate_only_correct=int((~ref_ok & candidate_ok).sum()),
                reference_only_correct=int((ref_ok & ~candidate_ok).sum()),
                both_wrong=int((~ref_ok & ~candidate_ok).sum()),
                candidate_minus_reference_accuracy_pp=float(delta.mean() * 100),
                paired_group_bootstrap_95_ci_pp=np.percentile(boot * 100, [2.5, 97.5]).tolist(),
                candidate_higher_gold_probability=int((gold_prob(candidate) > gold_prob(reference)).sum()))


def compare_files(reference_path, candidate_path):
    reference = read_lines(reference_path)
    candidate_rows = read_lines(candidate_path)
    candidate = {row['id']: row for row in candidate_rows}
    if len(reference) != len(candidate) or {row['id'] for row in reference} != set(candidate):
        raise ValueError('Predictions do not cover the same unique IDs')
    if len(candidate) != len(candidate_rows):
        raise ValueError('Duplicate candidate ID')
    aligned = [candidate[row['id']] for row in reference]
    fields = ('id', 'label', 'premise_group')
    if any(any(a[field] != b[field] for field in fields) for a, b in zip(reference, aligned)):
        raise ValueError('Prediction labels or premise groups differ')
    return audit(np.array([r['label'] for r in reference]), [r['premise_group'] for r in reference],
                 np.array([r['logits'] for r in reference]), np.array([r['logits'] for r in aligned]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    fit = modes.add_parser('fit-cache')
    fit.add_argument('--data-dir', default='cpu_screen_data')
    fit.add_argument('--cache-dir', default='cpu_screen_cache')
    fit.add_argument('--depth', type=int, default=8)
    predict = modes.add_parser('predictions')
    predict.add_argument('--reference', required=True)
    predict.add_argument('--candidate', required=True)
    args = parser.parse_args()
    if args.mode == 'predictions':
        reference, candidate = inside(args.reference), inside(args.candidate)
        result = dict(reference=str(reference), candidate=str(candidate),
                      comparison=compare_files(reference, candidate))
    else:
        from experiment import load_rows, read_cache

        args.cache_dir = inside(args.cache_dir)
        rows = load_rows(inside(args.data_dir), 'fit')
        args.max_length = read_json(args.cache_dir / 'teacher_fit.json')['max_length']
        names = ('teacher', 'full', f'd{args.depth}')
        logits = {name: read_cache(args, name, 'fit', rows)[0] for name in names}
        groups = [hashlib.sha256(' '.join(row['premise'].lower().split()).encode()).hexdigest() for row in rows]
        labels = np.array([row['label'] for row in rows])
        result = dict(scope='fit; descriptive only', cache_dir=str(args.cache_dir), comparisons={
            f'teacher_vs_{name}': audit(labels, groups, logits[name], logits['teacher']) for name in names[1:]})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
