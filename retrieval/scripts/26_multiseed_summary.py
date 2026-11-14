"""Aggregate comparable matched comparisons over training seeds.

Input: JSON files from 19_compare_matched.py. Avoids pseudo-significance
from treating repeated queries across seeds as independent observations.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from common import save_json


def aggregate(paths):
    if not paths:raise ValueError('Supply 2+ matched comparisons at multiple seeds')
    seen=set();records=defaultdict(list);base_signature=None;compared_methods=None
    for path in paths:
        obj=json.loads(Path(path).read_text(encoding='utf8'))
        cfg=obj['matched_config'];seed=cfg['seed']
        if seed in seen:raise ValueError('Duplicate training seed '+str(seed))
        seen.add(seed)
        sig={k:v for k,v in cfg.items() if k!='seed'}
        if base_signature is None:base_signature=sig
        if sig!=base_signature:raise ValueError('Configs differ beyond seed; refuse aggregation')
        methods=set(obj['models'])
        if compared_methods is None:compared_methods=methods
        if compared_methods!=methods:raise ValueError('Missing/different methods between seeds')
        for r in obj['per_group']:
            if r['group']=='all':
                records[r['method']].append({'seed':seed,'delta':float(r['delta_ndcg10_vs_matched_sft']),
                  'n_queries':r['n_queries']})
    if len(seen)<2:raise ValueError('Need two or more distinct seeds')
    report={}
    for method,vals in sorted(records.items()):
        if len(vals)!=len(seen):raise ValueError('Missing method '+method)
        a=np.array([v['delta'] for v in vals]);report[method]={
            'n_seeds':len(a),'seed_deltas':sorted(vals,key=lambda x:x['seed']),
            'mean_delta_ndcg10':float(a.mean()),'sample_std_across_seed_deltas':float(a.std(ddof=1)),
            'seeds_with_positive_delta':int((a>0).sum())}
    return {'matched_config_except_seed':base_signature,'n_seeds':len(seen),
       'methods':report,'warning':'Seed std is NOT a statistical confidence interval; same dev queries reused across seeds. 2-3 seeds give only preliminary stability evidence.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparisons',nargs='+')
    p.add_argument('--out',default='results/extended/multiseed.json')
    a=p.parse_args();result=aggregate(a.comparisons)
    save_json(a.out,result)
    lines=['# Multi-seed matched comparison','',f"Seeds: {result['n_seeds']}",
         '', '| Method | Mean Δ nDCG@10 | Seed-to-seed SD | Positive seeds |',
         '|---|---:|---:|---:|']
    for name,row in result['methods'].items():
        lines.append(f"| {name} | {row['mean_delta_ndcg10']:+.5f} | {row['sample_std_across_seed_deltas']:.5f} | {row['seeds_with_positive_delta']}/{row['n_seeds']} |")
    lines+=['','**Warning:** No statistical significance claim from this table. Query bootstrap CIs in each seed and independent evaluation remain necessary.']
    Path(a.out).with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

if __name__=='__main__':main()
