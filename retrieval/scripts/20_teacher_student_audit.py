"""Offline frozen teacher/student retrieval diagnosis (custom SciFact dev ONLY).

Reads existing per-query ranking artifacts; does not infer teacher correctness from
param count, and does not train anything. Run from the original GR2 root.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import load_scifact, save_json

TEACHER='sentence-transformers/all-mpnet-base-v2'
STUDENT='sentence-transformers/all-MiniLM-L6-v2'


def rank_first(top, relevant):
    return next((i+1 for i,d in enumerate(top) if d in relevant), None)


def bootstrap_mean(vals, repeats=5000, seed=2026):
    vals=np.asarray(vals,dtype=float)
    rng=np.random.default_rng(seed)
    sampled=vals[rng.integers(0,len(vals),size=(repeats,len(vals)))].mean(axis=1)
    return [float(np.quantile(sampled,q)) for q in (.025,.975)]


def audit(rows, queries, qrels):
    if TEACHER not in rows or STUDENT not in rows:
        raise ValueError('Both frozen teacher and student rankings are required')
    t={x['query_id']:x for x in rows[TEACHER]}
    s={x['query_id']:x for x in rows[STUDENT]}
    ids=set(queries)
    if set(t)!=ids or set(s)!=ids:
        raise ValueError('Refusing mismatched query IDs; expected original custom dev split')
    out=[]
    for q in sorted(ids):
        gold=set(qrels[q]); tr=t[q]['top10']; sr=s[q]['top10']
        if set(t[q]['positive_ids']) != gold or set(s[q]['positive_ids']) != gold:
            raise ValueError('Gold mismatch at '+q)
        delta=float(t[q]['ndcg10']-s[q]['ndcg10'])
        group='teacher_better' if delta>1e-10 else ('student_better' if delta< -1e-10 else 'tie')
        out.append({'query_id':q,'query':queries[q],'query_words':len(queries[q].split()),
            'gold_count':len(gold),'group':group,'teacher_ndcg10':float(t[q]['ndcg10']),
            'student_ndcg10':float(s[q]['ndcg10']),'delta_teacher_minus_student':delta,
            'teacher_first_relevant_rank_at10':rank_first(tr,gold),
            'student_first_relevant_rank_at10':rank_first(sr,gold),
            'top10_overlap':len(set(tr)&set(sr))/max(1,len(set(tr)|set(sr))),
            'teacher_top1_is_labeled_positive':bool(tr and tr[0] in gold),
            'student_top1_is_labeled_positive':bool(sr and sr[0] in gold)})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--errors',default='results/D03_frozen_full_dev_error_cases.json')
    p.add_argument('--data',default='data')
    p.add_argument('--out',default='results/extended/audit_frozen_teacher_student')
    a=p.parse_args()
    docs,queries,qrels=load_scifact(a.data,split='train',subset='dev',limit_queries=0)
    rows=json.loads(Path(a.errors).read_text(encoding='utf8'))
    records=audit(rows,queries,qrels)
    deltas=np.array([x['delta_teacher_minus_student'] for x in records])
    summary={
      'split':'SciFact custom dev from train SHA256, NOT official test',
      'n_queries':len(records),
      'mean_teacher_minus_student_ndcg10':float(deltas.mean()),
      'paired_query_bootstrap_ci95':bootstrap_mean(deltas),
      'counts':{k:sum(x['group']==k for x in records) for k in ('teacher_better','student_better','tie')},
      'mean_top10_jaccard':float(np.mean([x['top10_overlap'] for x in records])),
      'teacher_labeled_top1_rate':float(np.mean([x['teacher_top1_is_labeled_positive'] for x in records])),
      'student_labeled_top1_rate':float(np.mean([x['student_top1_is_labeled_positive'] for x in records])),
      'mean_ndcg_by_query_length':{},
      'warning':'nDCG tie DOES NOT imply identical rankings. qrels are incomplete; top1 not labeled positive is not definitive irrelevance.'}
    for label, pred in [('short_<=12_words',lambda n:n<=12),('middle_13_to_22',lambda n:13<=n<=22),('long_>=23',lambda n:n>=23)]:
        part=[x for x in records if pred(x['query_words'])]
        if part:summary['mean_ndcg_by_query_length'][label]={'n':len(part),'teacher':float(np.mean([x['teacher_ndcg10'] for x in part])), 'student':float(np.mean([x['student_ndcg10'] for x in part]))}
    prefix=Path(a.out);prefix.parent.mkdir(parents=True,exist_ok=True)
    save_json(str(prefix)+'.json',{'summary':summary,'per_query':records})
    with open(str(prefix)+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    worst=sorted(records,key=lambda x:x['delta_teacher_minus_student'])[:5]
    best=sorted(records,key=lambda x:x['delta_teacher_minus_student'],reverse=True)[:5]
    lines=['# Frozen teacher/student audit (custom dev)','',f"n={len(records)}, teacher−student ΔnDCG@10={summary['mean_teacher_minus_student_ndcg10']:+.5f}, paired-query CI={summary['paired_query_bootstrap_ci95']}",
        '',f"Wins/losses/ties (teacher perspective): {summary['counts']}",
        f"Top10 Jaccard overlap mean: {summary['mean_top10_jaccard']:.3f}",
        f"Labeled-positive top1 fraction: teacher {summary['teacher_labeled_top1_rate']:.3f}; student {summary['student_labeled_top1_rate']:.3f}",
        '', '## By query length', '', '| Slice | n | Teacher nDCG | Student nDCG |','|---|---:|---:|---:|']
    for k,v in summary['mean_ndcg_by_query_length'].items():
        lines.append(f"| {k} | {v['n']} | {v['teacher']:.4f} | {v['student']:.4f} |")
    for title, items in [('Teacher much worse (inspect first)',worst),('Teacher much better',best)]:
        lines+=['',f'## {title}','','| Query ID | ΔnDCG | Short query text |','|---|---:|---|']
        for r in items:
            txt=r['query'].replace('|','/').replace('\n',' ')[:120]
            lines.append(f"| {r['query_id']} | {r['delta_teacher_minus_student']:+.4f} | {txt} |")
    lines+=['','**Interpretation:** observed disagreements are hypothesis-generating only; no causal claim about why KD failed. The original custom dev is reused, not a new independent dataset.']
    Path(str(prefix)+'.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

if __name__=='__main__': main()
