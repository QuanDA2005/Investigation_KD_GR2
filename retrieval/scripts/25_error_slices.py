"""Fine-grained error slices on original custom dev, with matched SFT control.

Reuses 01_frozen.py outputs; NEVER trains. Slicing on evaluation outcomes is
exploratory, not proof of a new effect or an independent test.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import load_scifact,save_json

TEACHER='sentence-transformers/all-mpnet-base-v2'
STUDENT='sentence-transformers/all-MiniLM-L6-v2'


def _load(path):return json.loads(Path(path).read_text(encoding='utf8'))


def analyze(eval_data, error_map, frozen_map, queries, qrels, control='sft_hard'):
    runs={};results={};rows={}
    for rec in eval_data:
        model=rec['model']
        run_path=Path(model).parent/'run.json'
        if not run_path.is_file():raise FileNotFoundError(run_path)
        run=_load(run_path);method=run['method']
        if method in runs:raise ValueError('Duplicate method '+method)
        if rec.get('split')!='train' or rec.get('subset')!='dev' or rec.get('n_queries')!=len(queries):
            raise ValueError('Only original custom dev allowed')
        runs[method]=run;results[method]=rec
        rows[method]={r['query_id']:r for r in error_map[model]}
    if control not in runs:raise ValueError(f'Missing matched control {control}')
    keys=('seed','steps','batch','neg_per_query','lr','temperature','negatives','student')
    for method,run in runs.items():
        for key in keys:
            if run.get(key)!=runs[control].get(key):
                raise ValueError(f'Unmatched {key}: {method} vs {control}')
        if set(rows[method])!=set(queries):raise ValueError('Evaluation query IDs mismatch')
    if TEACHER not in frozen_map or STUDENT not in frozen_map:raise ValueError('Need frozen teacher/student audit')
    frozen_t={r['query_id']:r for r in frozen_map[TEACHER]}
    frozen_s={r['query_id']:r for r in frozen_map[STUDENT]}
    if set(frozen_t)!=set(queries) or set(frozen_s)!=set(queries):raise ValueError('Frozen query IDs mismatch')
    output=[]
    for method in runs:
        if method==control:continue
        for q in sorted(queries):
            b=rows[control][q];m=rows[method][q]
            gold=set(qrels[q])
            if set(b['positive_ids'])!=gold or set(m['positive_ids'])!=gold:
                raise ValueError(f'Ground truth changed: {q}')
            td=float(frozen_t[q]['ndcg10']-frozen_s[q]['ndcg10'])
            bucket='teacher_better' if td>1e-10 else ('student_better' if td< -1e-10 else 'tie')
            words=len(queries[q].split())
            qlen='short_<=12' if words<=12 else ('middle_13_22' if words<=22 else 'long_>=23')
            output.append({'method':method,'query_id':q,'text':queries[q][:300],
                 'n_words':words,'length_bucket':qlen,'gold_count':len(gold),
                 'frozen_winner':bucket,'control_ndcg10':float(b['ndcg10']),
                 'method_ndcg10':float(m['ndcg10']),
                 'delta_ndcg10':float(m['ndcg10']-b['ndcg10']),
                 'top10_overlap':len(set(m['top10'])&set(b['top10']))/10.0})
    return output, runs


def slices(rows):
    output=[]
    for method in sorted(set(x['method'] for x in rows)):
        m=[x for x in rows if x['method']==method]
        for field in ('all','length_bucket','gold_count','frozen_winner'):
            vals=['all'] if field=='all' else sorted(set(str(x[field]) for x in m))
            for val in vals:
                subset=m if field=='all' else [x for x in m if str(x[field])==val]
                a=np.array([x['delta_ndcg10'] for x in subset])
                output.append({'method':method,'group_by':field,'value':val,'n':len(subset),
                  'mean_delta_ndcg10':float(a.mean()),'win':int((a>1e-10).sum()),
                  'loss':int((a< -1e-10).sum()),'tie':int((abs(a)<=1e-10).sum())})
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval',required=True)
    p.add_argument('--frozen-errors',default='results/D03_frozen_full_dev_error_cases.json')
    p.add_argument('--data',default='data')
    p.add_argument('--control',default='sft_hard')
    p.add_argument('--out',default='results/extended/error_slices')
    a=p.parse_args()
    results=_load(a.eval)
    err=_load(str(Path(a.eval).with_suffix(''))+'_error_cases.json')
    docs,queries,qrels=load_scifact(a.data,split='train',subset='dev',limit_queries=0)
    records,runs=analyze(results,err,_load(a.frozen_errors),queries,qrels,a.control)
    out=slices(records)
    prefix=Path(a.out);prefix.parent.mkdir(parents=True,exist_ok=True)
    save_json(str(prefix)+'.json',{'n_query_ids':len(queries),'slice_summary':out,
       'warning':'Exploratory dev slices, not independent test; subgroup n may be small.'})
    with open(str(prefix)+'.csv','w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# Error slices vs matched SFT (custom dev)','',
       '| Method | Group | Value | n | Δ nDCG@10 | W / L / T |',
       '|---|---|---|---:|---:|---|']
    for r in out:
        lines.append(f"| {r['method']} | {r['group_by']} | {r['value']} | {r['n']} | {r['mean_delta_ndcg10']:+.5f} | {r['win']}/{r['loss']}/{r['tie']} |")
    lines+=['','**Note:** Compare same-seed/steps/batch/negative pool; group labels computed from frozen teacher/student on dev. Do not select method based only on one lucky slice.']
    Path(str(prefix)+'.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

if __name__=='__main__':main()
