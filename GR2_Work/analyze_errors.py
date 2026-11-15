"""Paired query slices and inspectable retrieval failures for a completed GR2 run."""
import argparse
import json
import statistics
from pathlib import Path


def read_rows(path, arms):
    groups = {arm: {} for arm in arms}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["arm"] in groups:
                groups[row["arm"]][row["qid"]] = row
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--arm", default="relevance_flip")
    parser.add_argument("--control", default="relevance_rank")
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or args.arm == args.control:
        parser.error("Use a completed run and two distinct arms")
    arms = {args.arm, args.control, "pca"}
    cases = {}
    for seed in manifest["key"]["seeds"]:
        source = args.run / f"w{args.width}" / f"seed_{seed}" / "queries.jsonl"
        rows = read_rows(source, arms)
        if not rows["pca"] or any(group.keys() != rows["pca"].keys() for group in rows.values()):
            raise ValueError(f"Missing arm or mismatched queries in {source}")
        for qid, pca in rows["pca"].items():
            proposal, control = rows[args.arm][qid], rows[args.control][qid]
            case = cases.setdefault(qid, {"qid": qid, **pca["slice"], "pca_loss": bool(pca["lost_gold"]),
                                          "gold": pca["gold"], "pca_lost_gold": pca["lost_gold"],
                                          "seed_details": []})
            case["seed_details"].append({"seed": seed, "ndcg_delta": proposal["ndcg"] - control["ndcg"],
                                         "recall_delta": proposal["recall"] - control["recall"],
                                         "arm_top": proposal["top"], "control_top": control["top"],
                                         "arm_lost_gold": proposal["lost_gold"],
                                         "control_lost_gold": control["lost_gold"]})
    for case in cases.values():
        for metric in ("ndcg", "recall"):
            case[f"{metric}_delta"] = statistics.mean(row[f"{metric}_delta"] for row in case["seed_details"])
    slices = {"all": list(cases.values())}
    for key in ("pca_loss", "number", "negation"):
        slices[key] = [case for case in cases.values() if case[key]]
        slices[f"without_{key}"] = [case for case in cases.values() if not case[key]]
    ranked = sorted(cases.values(), key=lambda case: (case["ndcg_delta"], case["qid"]))
    result = {"arm": args.arm, "control": args.control, "width": args.width,
              "slices": {name: {"queries": len(rows), **{
                  f"mean_{metric}_delta": statistics.mean(row[f"{metric}_delta"] for row in rows) if rows else None
                  for metric in ("ndcg", "recall")
              }} for name, rows in slices.items()},
              "largest_drops": [row for row in ranked if row["ndcg_delta"] < -1e-10][:10],
              "largest_gains": [row for row in reversed(ranked) if row["ndcg_delta"] > 1e-10][:10]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(args.out)


if __name__ == "__main__":
    main()

