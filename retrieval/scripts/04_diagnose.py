"""Compare per-query nDCG errors across frozen/KD/SFT model runs.
No model training. Results provide candidate failure slices, NOT verified research gaps.
Usage:
 python scripts/04_diagnose.py --base results/frozen_dev30_error_cases.json \
      --trained results/trained_dev30_error_cases.json --out results/diagnosis.json
The --base and --trained files are produced by scripts/01_frozen.py.
"""
import argparse, json
from pathlib import Path
from trace_utils import section
import numpy as np

def read_json(path):
    with open(path, encoding='utf8') as f: return json.load(f)

def index_models(payload):
    return {name:{row['query_id']:row for row in rows} for name,rows in payload.items()}

def paired_bootstrap_ci(deltas,seed=42,reps=1500):
    x=np.asarray(deltas,dtype=float)
    if len(x)<2:return None
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(x),size=(reps,len(x)))
    sims=x[idx].mean(axis=1)
    return [float(np.quantile(sims,.025)),float(np.quantile(sims,.975))]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',required=True);ap.add_argument('--trained',required=True)
    ap.add_argument('--out',default='results/diagnosis.json')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--explain',action='store_true')
    args=ap.parse_args()
    base=index_models(read_json(args.base));trained=index_models(read_json(args.trained))
    if args.explain:
        section('DIAG-INPUT','KET QUA CUA CAC MODEL THEO QUERY_ID','Compare on SAME query IDs; files contain rankings, not raw embedding vectors')
        print('  base models:',list(base));print('  trained models:',list(trained))
    # user chooses baseline name carefully; default all comparisons cross files; match on qid
    report=[]
    for n0,rows0 in base.items():
      for n1,rows1 in trained.items():
        qids=sorted(rows0.keys()&rows1.keys())
        if not qids:continue
        diffs=np.array([float(rows1[q]['ndcg10'])-float(rows0[q]['ndcg10']) for q in qids])
        if args.explain:
            section('DIAG-DELTA','EACH QUERY: nDCG_NEW(q) - nDCG_BASE(q)','Only observational differences, not proof of mechanism')
            print('  first 5 paired qid & deltas:',list(zip(qids,diffs.tolist()))[:5])
        ordered=sorted(zip(qids,diffs.tolist()),key=lambda t:t[1])
        report.append({'base':n0,'candidate':n1,'n_common_queries':len(qids),'mean_delta_ndcg10':float(diffs.mean()),
          'wins':int((diffs>1e-12).sum()),'losses':int((diffs< -1e-12).sum()),'ties':int((abs(diffs)<=1e-12).sum()),
          'paired_bootstrap_95_ci':paired_bootstrap_ci(diffs,seed=args.seed),
          'largest_regressions':[{'query_id':q,'delta_ndcg10':d,'base_top10':rows0[q]['top10'],'candidate_top10':rows1[q]['top10']} for q,d in ordered[:10]],
          'largest_improvements':[{'query_id':q,'delta_ndcg10':d} for q,d in ordered[-10:]],
          'caution':'Exploratory query-level CI; independent datasets, multiple seeds and strong near-prior baselines needed for method claims.'})
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps([{'base':r['base'],'candidate':r['candidate'],'mean_delta_ndcg10':r['mean_delta_ndcg10'],'CI':r['paired_bootstrap_95_ci']} for r in report],indent=2))
if __name__=='__main__':main()
