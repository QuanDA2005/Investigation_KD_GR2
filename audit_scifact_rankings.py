"""Recompute exploratory candidate coverage from the saved GR2 top-10 rankings."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def read_results(archive, filename):
    matches = [name for name in archive.namelist() if name.endswith("/results/" + filename)]
    if not matches:
        matches = [name for name in archive.namelist() if name == "results/" + filename]
    if len(matches) != 1:
        raise ValueError(f"Expected one archived results file named {filename}, got {matches}")
    return json.loads(archive.read(matches[0]))


def index_rows(rows):
    indexed = {}
    for row in rows:
        qid = row.get("query_id", row.get("qid"))
        ranking = row["top10"]
        gold = set(row.get("positive_ids", row.get("positives")))
        if qid is None or qid in indexed or not gold or len(set(ranking)) != 10:
            raise ValueError(f"Unexpected query, qrels or top-10 list for {qid}")
        indexed[qid] = ranking, gold
    return indexed


def ndcg(ranked, gold):
    discounts = [1 / math.log2(rank + 2) for rank in range(10)]
    return sum(w for d, w in zip(ranked, discounts) if d in gold) / sum(discounts[: len(gold)])


def rrf(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, did in enumerate(ranking, 1):
            scores[did] = scores.get(did, 0) + 1 / (60 + rank)
    # Stable ties by source priority and rank, via dict insertion order.
    return sorted(scores, key=scores.get, reverse=True)[:10]


def paired_ci(deltas, draws=10000):
    rng = random.Random(42)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    return [samples[int(0.025 * draws)], samples[int(0.975 * draws)]]


def analyze(archive):
    frozen = read_results(archive, "D03_frozen_full_dev_error_cases.json")
    teacher = index_rows(frozen["sentence-transformers/all-mpnet-base-v2"])
    student = index_rows(frozen["sentence-transformers/all-MiniLM-L6-v2"])
    bm25 = index_rows(read_results(archive, "D04_bm25_full_dev_ranked.json"))
    if not student or teacher.keys() != student.keys() or bm25.keys() != student.keys():
        raise ValueError("Saved rankings must have identical query IDs")

    rows = {name: [] for name in ("MiniLM", "MPNet", "BM25", "RRF_MiniLM_BM25", "RRF_all")}
    headroom = {
        "MPNet_adds_missing_vs_MiniLM": 0,
        "BM25_adds_missing_vs_MiniLM": 0,
        "MPNet_adds_missing_vs_MiniLM_and_BM25": 0,
        "none_of_three_retrieves_any_positive": 0,
    }
    for qid in sorted(student):
        s, gold = student[qid]
        t, teacher_gold = teacher[qid]
        b, bm25_gold = bm25[qid]
        if gold != teacher_gold or gold != bm25_gold:
            raise ValueError(f"Qrels differ for {qid}")
        rankings = (s, t, b, rrf(s, b), rrf(s, t, b))
        for values, ranked in zip(rows.values(), rankings):
            values.append((ndcg(ranked, gold), len(gold.intersection(ranked)) / len(gold)))
        missing = gold.difference(s)
        headroom["MPNet_adds_missing_vs_MiniLM"] += bool(missing.intersection(t))
        headroom["BM25_adds_missing_vs_MiniLM"] += bool(missing.intersection(b))
        headroom["MPNet_adds_missing_vs_MiniLM_and_BM25"] += bool(missing.difference(b).intersection(t))
        headroom["none_of_three_retrieves_any_positive"] += not gold.intersection(s + t + b)

    summary = {}
    for name, values in rows.items():
        deltas = [a[0] - b[0] for a, b in zip(values, rows["MiniLM"])]
        summary[name] = {
            "ndcg@10": mean(x[0] for x in values),
            "recall@10": mean(x[1] for x in values),
            "delta_ndcg_vs_MiniLM": mean(deltas),
            "paired_bootstrap_95": paired_ci(deltas) if any(deltas) else [0.0, 0.0],
            "win_tie_loss_vs_MiniLM": [sum(x > 0 for x in deltas), deltas.count(0), sum(x < 0 for x in deltas)],
        }
    fusion_delta = [a[0] - b[0] for a, b in zip(rows["RRF_all"], rows["RRF_MiniLM_BM25"])]
    return {
        "scope": "GR2 custom-dev, saved top 10 per retriever; RRF constant 60; no new encoder inference",
        "queries": len(student),
        "metrics": summary,
        "RRF_all_vs_RRF_MiniLM_BM25": {"delta_ndcg": mean(fusion_delta), "paired_bootstrap_95": paired_ci(fusion_delta)},
        "candidate_coverage_queries": headroom,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        result = json.dumps(analyze(archive), indent=2)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
