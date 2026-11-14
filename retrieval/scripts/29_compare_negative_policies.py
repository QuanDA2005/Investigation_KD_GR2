"""Compare SFT retriever after random/BM25/dense/hybrid negative mining.

Input multiple saved 01_frozen.py eval JSONs as strategy=path. Each MUST
contain a matched SFT checkpoint and the same SciFact custom dev queries.
Reports paired-query bootstraps for policy differences, not novelty.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from common import save_json


def _read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def read_sft(path):
    evals=_read(path)
    errors=_read(str(Path(path).with_suffix(''))+'_error_cases.json')
    for rec in evals:
        model=rec['model']
        meta=_read(Path(model).parent/'run.json')
        if meta.get('method')!='sft_hard':continue
        if rec.get('split')!='train' or rec.get('subset')!='dev' or rec.get('n_queries')!=169:
            raise ValueError('Require custom dev 169 queries')
        return meta,rec,{r['query_id']:r for r in errors[model]}
    raise ValueError(f'Missing sft_hard checkpoint in {path}')


def compare(pairs,ref='dense',bootstrap=3000,seed=2026):
    runs={k:read_sft(v) for k,v in pairs.items()}
    if ref not in runs:raise ValueError('Missing reference negative policy '+ref)
    bm,br,be=runs[ref]
    needed=('seed','steps','batch','neg_per_query','lr','temperature','student')
    for name,(meta,rec,errors) in runs.items():
        for k in needed:
            if meta.get(k)!=bm.get(k):raise ValueError(f'Not matched on {k}: {name}')
        if set(errors)!=set(be):raise ValueError(f'Query IDs different: {name}')
        for q in be:
            if set(errors[q]['positive_ids'])!=set(be[q]['positive_ids']):
                raise ValueError(f'Qrels mismatch for query {q}')
    rng=np.random.default_rng(seed)
    out=[]
    for policy,(meta,rec,err) in sorted(runs.items()):
        qids=sorted(be)
        delta=np.asarray([float(err[q]['ndcg10']-be[q]['ndcg10']) for q in qids])
        means=delta[rng.integers(0,len(delta),size=(bootstrap,len(delta)))].mean(axis=1)
        out.append({'policy':policy,'n_queries':len(qids), 'ndcg10':float(rec['ndcg@10']),
           'delta_vs_'+ref:float(delta.mean()),'paired_bootstrap_ci95':[float(np.quantile(means,.025)),float(np.quantile(means,.975))],
           'wins':int((delta>1e-10).sum()),'losses':int((delta< -1e-10).sum()),
           'negative_pool':meta.get('negatives')})
    return {'same_conditions':{k:bm.get(k) for k in needed},'reference':ref,'comparison':out,
      'warning':'Different negative pools intentionally change training samples. Query bootstrap does not capture training-seed variance; candidate false negatives are possible.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evals',nargs='+',help='strategy=path e.g. dense=results/next_round/eval_100steps_seed42.json')
    p.add_argument('--reference',default='dense')
    p.add_argument('--out',default='results/extended/negative_policy_comparison.json')
    a=p.parse_args()
    pairs={}
    for spec in a.evals:
        if '=' not in spec:raise ValueError('Use strategy=path')
        k,v=spec.split('=',1)
        if k in pairs:raise ValueError('Duplicate strategy')
        pairs[k]=v
    data=compare(pairs,a.reference)
    save_json(a.out,data)
    lines=['# Negative sampling controls (SFT only)','',
           '| Pool | SFT nDCG@10 | Δ vs reference | 95% paired-query CI | W/L |',
           '|---|---:|---:|---|---|']
    for r in data['comparison']:
        d=r['delta_vs_'+a.reference];ci=r['paired_bootstrap_ci95']
        lines.append(f"| {r['policy']} | {r['ndcg10']:.5f} | {d:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | {r['wins']}/{r['losses']} |")
    lines+=['','**Warning:** same seed is not multi-seed evidence. This isolates negative pool choice under matched SFT settings; does not prove why a method is better.']
    Path(a.out).with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

if __name__=='__main__':main()
