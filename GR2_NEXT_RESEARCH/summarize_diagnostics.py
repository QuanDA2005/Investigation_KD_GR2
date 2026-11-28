"""Add conditional two-seed supervised controls and explicit total storage costs."""
import argparse
import json
from pathlib import Path

import numpy as np

from diagnostic_suite import HERE, dump, paired_contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(HERE):
        raise ValueError('Run must be within GR2_NEXT_RESEARCH')
    h1 = json.loads((run/'h1_compression.json').read_text(encoding='utf-8'))
    records = {'fit':{},'dev':{}}
    with (run/'h1_perquery.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            records[row['split']].setdefault(row['arm'],[]).append(row)
    output = {'interpretation':'Historical supervised 64D projection versus strong precision baseline; this is not new KD training.',
              'conditional_ci_warning':'Query bootstrap conditions on these two archived seeds. Two-level query+seed intervals exploratory with n=2 seeds.',
              'storage':h1['payloads'], 'comparisons':{}}
    for split,arms in records.items():
        for kind in ('sft','random'):
            a,b = [arms[f'archived_{kind}64_seed{seed}'] for seed in (42,73)]
            if [r['qid'] for r in a] != [r['qid'] for r in b]:
                raise ValueError('Seed qids differ')
            mean_rows = [{'ndcg':(r['ndcg']+s['ndcg'])/2} for r,s in zip(a,b,strict=True)]
            seed_metrics = [h1['metrics'][split][f'archived_{kind}64_seed{seed}']['ndcg'] for seed in (42,73)]
            info = {'seeds':[42,73], 'ndcg_per_seed':seed_metrics,'ndcg_seed_mean':float(np.mean(seed_metrics)),
                    'ndcg_seed_sd':float(np.std(seed_metrics,ddof=1)),'versus':{}}
            for baseline in ('pca64_fp32','pca128_fp16','pca256_int8_global','full384_fp32'):
                base = arms[baseline]
                delta = np.array([[row['ndcg']-ref['ndcg'] for row,ref in zip(seed_rows,base,strict=True)] for seed_rows in (a,b)])
                rng = np.random.default_rng(951)
                query_draw = rng.integers(delta.shape[1],size=(3000,delta.shape[1]))
                seed_draw = rng.integers(2,size=(3000,2))
                boot = delta[seed_draw[:,:,None],query_draw[:,None,:]].mean(axis=(1,2))
                info['versus'][baseline] = {**paired_contrast(mean_rows,base),
                    'delta_per_seed':delta.mean(1).tolist(),
                    'exploratory_query_and_seed_bootstrap95':np.quantile(boot,[.025,.975]).tolist()}
            output['comparisons'].setdefault(split,{})[kind] = info
    dump(run/'h1_supervised_comparison.json',output)
    print(json.dumps(output['comparisons']['dev'],indent=2))


if __name__ == '__main__':
    main()
