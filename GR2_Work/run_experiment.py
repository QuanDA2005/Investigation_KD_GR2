"""Run preregistered width compression experiments on original GR2 SciFact."""
import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

from gr2_data import file_sha256, load_data, load_vectors
from gr2_projection import Config, fit_pca, prepare_boundary, run_width, seed_list

COMPARISONS = (
    ("flip", "boundary"), ("flip", "rank"), ("flip", "shuffle"),
    ("relevance_flip", "relevance_rank"), ("relevance_flip", "flip"),
    ("relevance_flip", "relevance_residual"),
    ("relevance_flip", "center"), ("relevance_flip", "sft"), ("relevance_flip", "pca"),
)


def dump(out, obj):
    with out.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False, default=float)
        handle.write("\n")


def contrast(a, b):
    delta = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    rng = np.random.default_rng(951)
    query_draws = rng.integers(delta.shape[1], size=(3000, delta.shape[1]))
    by_query = delta.mean(axis=0)
    query_ci = np.quantile(by_query[query_draws].mean(axis=1), [.025, .975])
    seed_draws = rng.integers(delta.shape[0], size=(3000, delta.shape[0]))
    paired = delta[seed_draws[:, :, None], query_draws[:, None, :]].mean(axis=(1, 2))
    return {
        "delta": float(delta.mean()), "seed_deltas": delta.mean(axis=1).tolist(),
        "ci95_queries_given_seeds": query_ci.tolist(),
        "ci95_query_and_seed_exploratory": np.quantile(paired, [.025, .975]).tolist(),
        "query_win_tie_loss_mean_over_seeds": [
            int((by_query > 1e-10).sum()), int((abs(by_query) <= 1e-10).sum()),
            int((by_query < -1e-10).sum())],
    }


def summarize(seed_records, pca):
    metrics = ("ndcg", "recall", "hit", "fidelity")
    output = {}
    for name, per_seed in seed_records.items():
        entry = {}
        for metric in metrics:
            values = [float(np.mean([q[metric] for q in rows])) for rows in per_seed]
            entry[metric] = {"mean": float(np.mean(values)), "per_seed": values,
                             "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
        entry["boundary_error_by_seed"] = [
            sum(q["boundary_wrong"] for q in rows) / max(1, sum(q["boundary_pairs"] for q in rows))
            for rows in per_seed]
        entry["queries_losing_gold_vs_full_by_seed"] = [sum(bool(q["lost_gold"]) for q in rows) for rows in per_seed]
        entry["queries_gaining_gold_vs_full_by_seed"] = [sum(bool(q["new_gold"]) for q in rows) for rows in per_seed]
        harm = [i for i, row in enumerate(pca) if row["lost_gold"]]
        entry["pca_harm_slice"] = {
            "queries": len(harm),
            "ndcg_per_seed": [float(np.mean([rows[i]["ndcg"] for i in harm])) if harm else None
                              for rows in per_seed],
            "fully_repaired_gold_losses_per_seed": [
                sum(not set(rows[i]["lost_gold"]).intersection(pca[i]["lost_gold"]) for i in harm)
                for rows in per_seed],
        }
        output[name] = entry
    comparisons = {}
    for a, b in COMPARISONS:
        comparisons[f"{a}_minus_{b}"] = {
            metric: contrast([[q[metric] for q in rows] for rows in seed_records[a]],
                             [[q[metric] for q in rows] for rows in seed_records[b]])
            for metric in metrics
        }
    return {"arms": output, "contrasts": comparisons}


def output_errors(path, records, eval_ids, doc_ids, flags):
    with path.open("x", encoding="utf-8") as handle:
        for arm, rows in records.items():
            for qid, row in zip(eval_ids, rows, strict=True):
                row = dict(row)
                for key in ("gold", "lost_gold", "new_gold", "top"):
                    row[key] = [doc_ids[i] for i in row[key]]
                handle.write(json.dumps({"arm": arm, "qid": qid, "slice": flags[qid], **row},
                                        ensure_ascii=False, default=float) + "\n")


def query_flags(qids, query_text):
    return {qid: {"number": bool(re.search(r"\d", query_text[qid])),
                  "negation": bool(re.search(r"\b(no|not|without|never|neither|lack[s]?)\b",
                                             query_text[qid], flags=re.I))}
            for qid in qids}


def cost_device(device):
    return {"device": str(device), "platform": platform.platform(), "python": sys.version.split()[0],
            "numpy": np.__version__, "torch": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(),
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def verify_lock(path, key):
    original = json.loads(path.read_text(encoding="utf-8"))
    if original.get("stage") != "dev" or original.get("status") != "complete":
        raise ValueError("Lock must be a completed dev manifest.json")
    if original.get("key") != key:
        raise ValueError("Data, cache, code, seeds, or settings differ from the locked dev run")
    return file_sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--mpnet-cache", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=("dev", "test"), default="dev")
    parser.add_argument("--lock", type=Path, help="manifest.json from the completed dev run")
    parser.add_argument("--screen", action="store_true", help="Only report pre-training fit pair counts")
    parser.add_argument("--widths", type=seed_list, default=[64, 128])
    parser.add_argument("--seeds", type=seed_list, default=[42, 73, 101])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    defaults = Config()
    for field in fields(defaults):
        default = getattr(defaults, field.name)
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    config = Config(**{field.name: getattr(args, field.name) for field in fields(defaults)})
    if (min(args.threads, config.k, config.radius, config.top, config.epochs, config.batch, *args.widths) < 1
            or any(not math.isfinite(x) or x <= 0 for x in (config.lr, config.temperature))
            or any(not math.isfinite(x) or x < 0 for x in (config.bonus, config.kd_weight))
            or config.benchmark < 0):
        parser.error("Invalid settings: use positive widths/batches/epochs/lr/temperature and nonnegative weights")
    if (args.stage == "test") != (args.lock is not None):
        parser.error("Only --stage test takes and requires --lock")
    if args.screen and args.stage != "dev":
        parser.error("Fit-only screen requires --stage dev")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if args.out.exists():
        parser.error(f"Use a new output directory: {args.out}")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    dev_data = load_data(args.data, "dev")
    sources = ["gr2_data.py", "gr2_projection.py", "run_experiment.py"]
    key = {
        "data": dev_data.fingerprint, "cache_sha256": file_sha256(args.cache),
        "external_sha256": None if args.mpnet_cache is None else file_sha256(args.mpnet_cache),
        "code_sha256": {name: file_sha256(Path(__file__).parent / name) for name in sources},
        "widths": args.widths, "seeds": args.seeds, "config": asdict(config),
        "runtime": cost_device(device),
    }
    lock_hash = None if args.lock is None else verify_lock(args.lock, key)
    data = dev_data if args.stage == "dev" else load_data(args.data, "test")
    docs, query, meta = load_vectors(args.cache, data)
    if args.stage == "test" and meta.get("kind") != "dense":
        parser.error("The lexical/synthetic diagnostic cache is limited to dev")
    qindex = {qid: i for i, qid in enumerate(data.query_ids)}
    fit_rows = [qindex[qid] for qid in data.fit_ids]
    eval_rows = [qindex[qid] for qid in data.eval_ids]
    external, external_meta, external_values = None, None, None
    if args.mpnet_cache is not None:
        d, q, external_meta = load_vectors(args.mpnet_cache, data)
        external = (q[fit_rows] @ d.T, q[eval_rows] @ d.T)
        external_values = {"dimensions": d.shape[1], "bytes": d.numel() * d.element_size()}
    if any(width >= docs.shape[1] for width in args.widths):
        parser.error(f"Widths must be below full width {docs.shape[1]}")
    if not config.radius <= config.k or not config.k + config.radius <= config.top <= len(docs):
        parser.error("Require radius <= k and k + radius <= top <= documents")
    args.out.mkdir(parents=True, exist_ok=False)
    control = fit_pca(docs)
    if args.screen:
        center, axes = (tensor.to(device) for tensor in control)
        screen = {}
        for width in args.widths:
            *_, audit = prepare_boundary(docs.to(device), query[fit_rows].to(device),
                                          data.fit_gold, center, axes[:, :width],
                                          config, args.seeds[0])
            audit["passes_planned_fit_gate"] = (
                audit["queries_with_gold_inside_flip"] >= 25
                and audit["queries_with_distinct_relevance_masks"] >= 15)
            screen[str(width)] = audit
        dump(args.out / "fit_screen.json", {"key": key, "encoder": meta, "counts": screen})
        print(json.dumps(screen, indent=2))
        return
    split_ids = hashlib.sha256(("\n".join(data.fit_ids) + "\0" + "\n".join(data.eval_ids)).encode()).hexdigest()
    manifest = {"status": "complete", "stage": args.stage, "key": key, "split_sha256": split_ids,
                "dev_lock_sha256": lock_hash, "test_qrels_sha256": data.test_hash,
                "data_sizes": {"documents": len(docs), "fit": len(fit_rows), "eval": len(eval_rows)},
                "text_deduplication": data.excluded,
                "encoder": meta, "external_encoder": external_meta, "external_index": external_values}
    dump(args.out / "settings.json", {**manifest, "status": "started"})
    flags = query_flags(data.eval_ids, dict(zip(data.query_ids, data.queries, strict=True)))
    docs, fit, validation = docs.to(device), query[fit_rows].to(device), query[eval_rows].to(device)
    started = time.perf_counter()

    for width in args.widths:
        width_dir = args.out / f"w{width}"
        width_dir.mkdir()
        accumulated = {}
        by_seed = []
        for seed in args.seeds:
            result = run_width(docs, fit, validation, data.fit_gold, data.eval_gold, width, seed,
                               config, external=external, pca_fit=control)
            result_dir = width_dir / f"seed_{seed}"
            result_dir.mkdir()
            with (result_dir / "projection_weights.npz").open("xb") as handle:
                np.savez(handle, input_mean=result["center"].numpy(),
                         **{name: weight.numpy() for name, weight in result["weights"].items()})
            output_errors(result_dir / "queries.jsonl", result["records"], data.eval_ids, data.doc_ids, flags)
            for name, found in result["records"].items():
                accumulated.setdefault(name, []).append(found)
            details = {"seed": seed, "train": result["train"], "latency": result["timing"],
                       "fit_pair_diagnostic": result["panel"]}
            by_seed.append({"seed": seed, **result["panel"]})
            dump(result_dir / "diagnostics.json", details)
            print(f"{args.stage} | width {width} | seed {seed} | "
                  f"gold-inside flip queries {result['panel']['queries_with_gold_inside_flip']} | "
                  f"PCA gold losses {sum(bool(q['lost_gold']) for q in result['records']['pca'])}", flush=True)
        summary = summarize(accumulated, accumulated["pca"][0])
        payload = {"index_float32_bytes": len(docs) * width * 4,
                   "full_index_float32_bytes": docs.numel() * docs.element_size(),
                   "learned_projection_bytes": (docs.shape[1] * width + docs.shape[1]) * 4}
        summary.update({"fit_pair_diagnostic_by_seed": by_seed, "payload": payload})
        dump(width_dir / "summary.json", summary)
    manifest["experiment_seconds_excluding_cache"] = time.perf_counter() - started
    dump(args.out / "manifest.json", manifest)
    print(f"Complete: {args.out}")


if __name__ == "__main__":
    main()

