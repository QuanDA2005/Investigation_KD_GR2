"""Fit a small shared query/document projection on frozen SciFact embeddings."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def read_jsonl(path):
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                rows[row["_id"]] = row
    return rows


def positives(path, query_index, doc_index):
    result = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            qid, did = row["query-id"], row["corpus-id"]
            if int(row["score"]) > 0 and qid in query_index and did in doc_index:
                result.setdefault(qid, set()).add(doc_index[did])
    return result


def is_fit(qid):
    return int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16) % 5 != 0


def encode_or_load(args, doc_ids, docs, query_ids, queries):
    if args.cache.exists():
        with np.load(args.cache, allow_pickle=False) as cache:
            if (
                str(cache["model"]) != args.model
                or cache["doc_ids"].tolist() != doc_ids
                or cache["query_ids"].tolist() != query_ids
            ):
                raise ValueError("Cache model or ordered IDs differ. Use a new --cache file.")
            d = torch.as_tensor(cache["documents"], dtype=torch.float32)
            q = torch.as_tensor(cache["queries"], dtype=torch.float32)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model, device=args.device)
        d = torch.from_numpy(model.encode(
            docs, batch_size=args.encode_batch, normalize_embeddings=True, show_progress_bar=True
        )).float()
        q = torch.from_numpy(model.encode(
            queries, batch_size=args.encode_batch, normalize_embeddings=True, show_progress_bar=True
        )).float()
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        with args.cache.open("xb") as file:
            np.savez(file, model=args.model, doc_ids=doc_ids, query_ids=query_ids, documents=d.numpy(), queries=q.numpy())
    if (
        d.ndim != 2 or q.ndim != 2 or d.shape[1] != q.shape[1]
        or d.shape[0] != len(docs) or q.shape[0] != len(queries)
        or not torch.isfinite(d).all() or not torch.isfinite(q).all()
        or (d.norm(dim=-1) == 0).any() or (q.norm(dim=-1) == 0).any()
    ):
        raise ValueError("Cache contains invalid or zero embeddings")
    return F.normalize(d), F.normalize(q)


def project(x, center, weight):
    return F.normalize((x - center) @ weight, dim=-1)


def fit_candidates(scores, qids, qrels, top):
    # Put the full-width top list first so every arm uses the same boundary pairs.
    rows = np.argsort(-scores.numpy(), axis=1, kind="stable")[:, :top].tolist()
    for row, qid in zip(rows, qids):
        row.extend(sorted(qrels[qid].difference(row)))
    longest = max(map(len, rows))
    valid = torch.tensor([[True] * len(row) + [False] * (longest - len(row)) for row in rows])
    gold = torch.tensor([
        [i in qrels[qid] for i in row] + [False] * (longest - len(row))
        for row, qid in zip(rows, qids)
    ])
    ids = torch.tensor([row + [0] * (longest - len(row)) for row in rows])
    return ids, valid, gold


def pair_margins(scores, k, radius):
    inside = scores[:, k - radius : k, None]
    outside = scores[:, None, k : k + radius]
    return inside - outside


def boundary_error(scores, reference_indices, positive_margin, radius):
    boundary_scores = scores.gather(1, reference_indices)
    errors = (pair_margins(boundary_scores, 10, radius) <= 0) & positive_margin
    return errors.sum().item() / positive_margin.sum().item() if positive_margin.any() else None


def centered_mse(student, teacher, valid):
    residual = (student - teacher).masked_fill(~valid, 0)
    count = valid.sum(dim=-1)
    centered = (residual - (residual.sum(dim=-1) / count)[:, None]).masked_fill(~valid, 0)
    return (centered.square().sum(dim=-1) / count).mean()


def train_projection(args, method, docs, queries, ref, ids, valid, gold, center, initial, flips):
    rng = torch.Generator().manual_seed(args.seed)
    weight = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.AdamW([weight], lr=args.lr)
    for _ in range(args.epochs):
        for rows in torch.randperm(len(queries), generator=rng).split(args.fit_batch):
            q = project(queries[rows], center, weight)
            d = project(docs[ids[rows]], center, weight)
            score = torch.einsum("bd,bnd->bn", q, d)
            logits = score / args.temperature
            ce = (
                logits.masked_fill(~valid[rows], -torch.inf).logsumexp(dim=-1)
                - logits.masked_fill(~gold[rows], -torch.inf).logsumexp(dim=-1)
            ).mean()
            loss = ce
            if method == "center":
                loss = ce + args.kd_weight * centered_mse(score, ref[rows], valid[rows])
            if method in ("boundary", "flip"):
                residual = pair_margins(score - ref[rows], 10, args.radius).square()
                weights = 1 + args.flip_bonus * flips[rows].float() if method == "flip" else torch.ones_like(residual)
                kd = ((residual * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2))).mean()
                loss = ce + args.kd_weight * kd
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {method} loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return weight.detach()


def evaluate(scores, ref_ranks, qids, qrels):
    ranked = np.argsort(-scores.numpy(), axis=1, kind="stable")[:, :10]
    discounts = 1 / np.log2(np.arange(2, 12))
    ndcg, recall, overlap = [], [], []
    for row, reference, qid in zip(ranked, ref_ranks, qids):
        gold = qrels[qid]
        hits = set(row).intersection(gold)
        ndcg.append(sum(discounts[i] for i, did in enumerate(row) if did in gold) / sum(discounts[: len(gold)]))
        recall.append(len(hits) / len(gold))
        overlap.append(len(set(row).intersection(reference)) / 10)
    return {
        "ndcg@10": float(np.mean(ndcg)),
        "recall@10": float(np.mean(recall)),
        "reference_overlap@10": float(np.mean(overlap)),
    }, np.array(ndcg)


def paired_interval(deltas):
    rng = np.random.default_rng(42)
    draws = rng.choice(deltas, size=(5000, len(deltas)), replace=True).mean(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def run(args):
    torch.set_num_threads(args.threads)
    docs, queries = (read_jsonl(args.data / f"{kind}.jsonl") for kind in ("corpus", "queries"))
    doc_ids, query_ids = sorted(docs), sorted(queries)
    query_index = {qid: i for i, qid in enumerate(query_ids)}
    doc_index = {did: i for i, did in enumerate(doc_ids)}
    qrels = positives(args.data / "qrels" / "train.tsv", query_index, doc_index)
    fit_ids = sorted(qid for qid in qrels if is_fit(qid))
    eval_qrels = (
        qrels if args.eval == "dev" else positives(args.data / "qrels" / "test.tsv", query_index, doc_index)
    )
    eval_ids = sorted(qid for qid in eval_qrels if args.eval == "test" or not is_fit(qid))
    if not fit_ids or not eval_ids or set(fit_ids).intersection(eval_ids):
        raise ValueError("Expected nonempty disjoint fit and evaluation query IDs")
    if not 1 <= args.radius <= 10 or not 10 + args.radius <= args.top <= len(doc_ids):
        raise ValueError("Expected 1 <= radius <= 10 and 10 + radius <= top <= number of documents")
    full_d, full_q = encode_or_load(
        args, doc_ids, [f"{docs[did].get('title', '')} {docs[did]['text']}".strip() for did in doc_ids],
        query_ids, [queries[qid]["text"] for qid in query_ids],
    )
    if not 1 <= args.width < full_d.shape[1]:
        raise ValueError("Expected --width smaller than the original embedding width")

    fit_q = full_q[[query_index[qid] for qid in fit_ids]]
    eval_q = full_q[[query_index[qid] for qid in eval_ids]]
    fit_scores = fit_q @ full_d.T
    ids, valid, gold = fit_candidates(fit_scores, fit_ids, qrels, args.top)
    ref = fit_scores.gather(1, ids)

    center = full_d.mean(dim=0)
    centered = full_d - center
    _, vectors = torch.linalg.eigh(centered.T @ centered)
    initial = vectors[:, -args.width :].contiguous()
    pca_fit = project(fit_q, center, initial) @ project(full_d, center, initial).T
    flips = pair_margins(pca_fit.gather(1, ids), 10, args.radius) <= 0
    full_scores = eval_q @ full_d.T
    ref_boundary = torch.from_numpy(
        np.argsort(-full_scores.numpy(), axis=1, kind="stable")[:, : 10 + args.radius].copy()
    )
    ref_ranks = ref_boundary[:, :10].numpy()
    positive_margin = pair_margins(full_scores.gather(1, ref_boundary), 10, args.radius) > 0
    base, base_per_query = evaluate(full_scores, ref_ranks, eval_ids, eval_qrels)

    result = {
        "model": args.model,
        "fit_queries": len(fit_ids),
        "eval_queries": len(eval_ids),
        "documents": len(doc_ids),
        "eval": args.eval,
        "width": args.width,
        "bytes_per_doc_float32": 4 * args.width,
        "full_bytes_per_doc_float32": 4 * full_d.shape[1],
        "fit_pair_count": flips.numel(),
        "pca_fit_flip_fraction": float(flips.float().mean()),
        "seed": args.seed,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "full": base,
        "compressed": {},
    }
    rng = torch.Generator().manual_seed(args.seed)
    random_weight = torch.linalg.qr(torch.randn(full_d.shape[1], args.width, generator=rng)).Q
    scores_by_method = {}
    for method in ("truncate", "random", "pca", "ce", "center", "boundary", "flip"):
        if method == "truncate":
            scores = F.normalize(eval_q[:, : args.width]) @ F.normalize(full_d[:, : args.width]).T
        else:
            weight = initial
            if method == "random":
                weight = random_weight
            if method in ("ce", "center", "boundary", "flip"):
                weight = train_projection(args, method, full_d, fit_q, ref, ids, valid, gold, center, initial, flips)
            scores = project(eval_q, center, weight) @ project(full_d, center, weight).T
        summary, per_query = evaluate(scores, ref_ranks, eval_ids, eval_qrels)
        delta = per_query - base_per_query
        summary["boundary_inversion_or_tie_fraction"] = boundary_error(
            scores, ref_boundary, positive_margin, args.radius
        )
        summary["delta_ndcg_vs_full"] = float(delta.mean())
        summary["paired_95_vs_full"] = paired_interval(delta)
        result["compressed"][method] = summary
        scores_by_method[method] = per_query
    for control in ("pca", "ce", "center", "boundary"):
        delta = scores_by_method["flip"] - scores_by_method[control]
        result[f"flip_vs_{control}"] = {"delta_ndcg": float(delta.mean()), "paired_95": paired_interval(delta)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="The data/scifact directory")
    parser.add_argument("--cache", type=Path, default=Path("scifact_minilm_frozen.npz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--eval", choices=("dev", "test"), default="dev")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--top", type=int, default=32)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fit-batch", type=int, default=16)
    parser.add_argument("--encode-batch", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--kd-weight", type=float, default=5.0)
    parser.add_argument("--flip-bonus", type=float, default=3.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Device for encoder cache creation")
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.fit_batch, args.encode_batch) < 1:
        parser.error("epochs, threads and batch sizes must be positive")
    if min(args.temperature, args.lr) <= 0 or min(args.kd_weight, args.flip_bonus) < 0:
        parser.error("temperature and lr must be positive, kd-weight and flip-bonus nonnegative")
    if args.out.resolve() == args.cache.resolve():
        parser.error("--out and --cache must be different files")
    if args.out.exists():
        parser.error("Choose a new --out file")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(f"Saved {args.out} ({result['fit_queries']} fit / {result['eval_queries']} {args.eval})")


if __name__ == "__main__":
    main()
