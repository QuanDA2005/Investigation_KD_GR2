"""Recompute accuracy and paired changes from saved MNLI predictions."""
import csv
from pathlib import Path
from collections import Counter

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

base = Path(__file__).resolve().parent
arms = "F start8 start6 kd_more repair_guard pair mean_pair".split()
counts = Counter()
labels = None
for seed in ("12042", "14042", "16042"):
    rows = read(base / seed / "pred.csv")
    gold = {r["id"]: r["label"] for r in rows}
    assert len(rows) == len(gold) == 3000
    assert labels is None or labels == gold
    labels = gold
    summary = {r["arm"]: r for r in read(base / seed / "summary.csv")}
    for arm in arms:
        assert all(r[k] in {"0","1","2"} for r in rows for k in ("label",arm))
        correct = sum(r[arm] == r["label"] for r in rows)
        fixed = sum(r[arm] == r["label"] != r["start6"] for r in rows)
        broken = sum(r[arm] != r["label"] == r["start6"] for r in rows)
        ref = summary[arm]
        assert abs(correct / len(rows) * 100 - float(ref["accuracy"])) < 1e-7
        assert (fixed, broken) == (int(ref["fixed"]), int(ref["broken"]))
        counts[arm] += correct
for arm in arms:
    print(f"{arm:15} {counts[arm]/90:.2f}%")
