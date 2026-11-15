"""Explore complementarity of frozen SciFact retrieval runs.

Inputs: existing GR2 `results/D06_teacher_student_analysis.csv` and
`results/D04_bm25_full_dev_ranked.json` (all rankings are top-10 only).

No neural training. No test-set claims. Fusion RRF k=60 is fixed in advance.

Usage:
  python audit_ranking_complementarity.py --results results --out results/gap_audit
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean


def ndcg_at_10(ids, positives):
    k = min(10, len(positives))
    if not k:
        return 0.0
    idcg = sum(1 / math.log2(i + 2) for i in range(k))
    dcg = sum(1 / math.log2(i + 2) for i, doc in enumerate(ids[:10]) if doc in positives)
    return dcg / idcg


def rrf_top10(runs, k=60):
    scores, best_rank = {}, {}
    for ranking in runs:
        for i, doc in enumerate(ranking[:10]):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + i + 1)
            best_rank[doc] = min(i, best_rank.get(doc, i))
    return sorted(scores, key=lambda d: (-scores[d], best_rank[d], str(d)))[:10]


def bootstrap_diff(a, b, iterations=10000, seed=42):
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(iterations):
        ids = (rng.randrange(n) for __ in range(n))
        vals.append(sum(a[i] - b[i] for i in ids) / n)
    vals.sort()
    return vals[int(.025 * iterations)], vals[int(.975 * iterations)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results')
    parser.add_argument('--out', default='results/gap_audit')
    args = parser.parse_args()
    p = Path(args.results)
    rows = list(csv.DictReader((p / 'D06_teacher_student_analysis.csv').open(encoding='utf-8-sig', newline='')))
    bmruns = json.loads((p / 'D04_bm25_full_dev_ranked.json').read_text(encoding='utf-8'))
    bm = {str(x['qid']): x for x in bmruns}
    if len(rows) != len(bm) or {str(r['query_id']) for r in rows} != set(bm):
        raise ValueError('Query ID coverage differs between MPNet/MiniLM CSV and BM25 JSON')
    methods = ['BM25', 'MPNet', 'MiniLM', 'RRF_BM25_MPNet', 'RRF_BM25_MiniLM', 'RRF_3WAY', 'ORACLE_2WAY', 'ORACLE_3WAY']
    records = []
    for r in rows:
        qid = str(r['query_id'])
        br = bm[qid]
        pos = set(map(str, br['positives']))
        if pos != set(filter(None, str(r['gold_ids']).split(';'))):
            raise ValueError(f'Qrels inconsistent for qid={qid}')
        bm10 = list(map(str, br['top10']))
        tea = str(r['teacher_top10_ids']).split(';')
        stu = str(r['student_top10_ids']).split(';')
        teacher_score = ndcg_at_10(tea, pos)
        student_score = ndcg_at_10(stu, pos)
        if abs(teacher_score - float(r['teacher_ndcg10'])) > 1e-5 or abs(student_score - float(r['student_ndcg10'])) > 1e-5:
            raise ValueError(f'Ranking metric mismatch for query {qid}')
        dat = {
            'query_id': qid,
            'BM25': ndcg_at_10(bm10, pos),
            'MPNet': teacher_score,
            'MiniLM': student_score,
            'RRF_BM25_MPNet': ndcg_at_10(rrf_top10([bm10, tea]), pos),
            'RRF_BM25_MiniLM': ndcg_at_10(rrf_top10([bm10, stu]), pos),
            'RRF_3WAY': ndcg_at_10(rrf_top10([bm10, tea, stu]), pos),
            'ORACLE_2WAY': max(teacher_score, student_score),
            'ORACLE_3WAY': max(ndcg_at_10(bm10, pos), teacher_score, student_score),
            'teacher_student_jaccard': len(set(tea)&set(stu)) / len(set(tea)|set(stu))
        }
        records.append(dat)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'per_query_comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    means = {m: mean(r[m] for r in records) for m in methods}
    bm_v = [r['BM25'] for r in records]
    rrf_v = [r['RRF_3WAY'] for r in records]
    lo, hi = bootstrap_diff(rrf_v, bm_v)
    c = {
        'n_queries': len(records),
        'nDCG10_mean': means,
        'rrf3_vs_bm25_paired_bootstrap95': [lo,hi],
        'queries_rrf_better_than_bm25': sum(r['RRF_3WAY'] > r['BM25'] for r in records),
        'queries_rrf_worse_than_bm25': sum(r['RRF_3WAY'] < r['BM25'] for r in records),
        'queries_rrf_tied_with_bm25': sum(r['RRF_3WAY'] == r['BM25'] for r in records),
        'n_none_in_top10_any_of_three': sum(r['ORACLE_3WAY']==0 for r in records),
        'mean_teacher_student_top10_jaccard': mean(r['teacher_student_jaccard'] for r in records),
        'rrf_k': 60,
        'ranking_truncation_k': 10,
        'is_oracle_deployable': False,
        'is_independent_test_result': False,
        'reproducible_from_saved_rankings': True
    }
    (out / 'summary.json').write_text(json.dumps(c, ensure_ascii=False, indent=2),encoding='utf-8')
    md = ['# SciFact retrieval complementarity audit', '',
          '**Diagnostic only.** 169 custom dev queries; NO NEW TRAINING. Original rankings contain only top 10 per retriever.',
          'RRF uses fixed k=60 on the union of available top-10 lists; full-corpus RRF may differ. No tuning or dev-score model selection.',
          'Oracle rows select the best retrieval run using evaluation qrels. They are NOT a deployable result.', '',
          '| Run | nDCG@10 |', '|---|---:|']
    md += [f'| {m} | {means[m]:.6f} |' for m in methods]
    md += ['', f'Paired query bootstrap 95% CI, RRF_3WAY - BM25: [{lo:+.6f}, {hi:+.6f}]. Query bootstrap only, not seed variance.',
           f'RRF better/worse/tied vs BM25 on {c["queries_rrf_better_than_bm25"]}/{c["queries_rrf_worse_than_bm25"]}/{c["queries_rrf_tied_with_bm25"]} queries.',
           f'Queries no retriever can find any gold in top 10: {c["n_none_in_top10_any_of_three"]}.',
           '', 'Caveat: This was tested on already-observed dev data; external validation is required.',
           'Do not claim RRF improvement will transfer, or that any distillation has succeeded.']
    (out / 'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print((out / 'report.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
