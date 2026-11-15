"""Encode GR2 texts once with MiniLM/MPNet, or build a CPU-only lexical smoke cache."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from gr2_data import load_data, save_vectors
from gr2_projection import cuda_sync, distribution

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MPNET = "sentence-transformers/all-mpnet-base-v2"


def dense(data, args):
    from sentence_transformers import SentenceTransformer
    from importlib.metadata import version

    device = torch.device(args.device)
    model = SentenceTransformer(args.model, device=args.device, revision=args.revision,
                                local_files_only=args.local_only, trust_remote_code=False)
    model.eval()
    if args.max_length:
        model.max_seq_length = args.max_length
    cuda_sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    vectors = [model.encode(texts, batch_size=args.batch, normalize_embeddings=True, show_progress_bar=True)
               for texts in (data.docs, data.queries)]
    cuda_sync(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model_config = model[0].auto_model.config
    probe_ids = [data.query_ids.index(qid) for qid in data.fit_ids[:32]]
    repeats = 24
    measurements = []
    for i in range(repeats + 4):
        start = time.perf_counter()
        model.encode([data.queries[probe_ids[i % len(probe_ids)]]],
                     normalize_embeddings=True, show_progress_bar=False)
        cuda_sync(device)
        if i >= 4:
            measurements.append((time.perf_counter() - start) * 1000)
    return *vectors, {"kind": "dense", "model": args.model, "device": args.device,
                      "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      "requested_revision": args.revision, "resolved_revision": model_config._commit_hash,
                      "batch": args.batch, "max_length": model.max_seq_length, "seconds": elapsed,
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                      "cuda_peak_allocated_bytes": peak, "query_encode_batch1": distribution(measurements),
                      "torch": torch.__version__, "sentence_transformers": version("sentence-transformers")}


def lexical(data, dimensions):
    """Text-only diagnostic. Both vocabulary and SVD fit on the shared corpus."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits

    start = time.perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30_000, sublinear_tf=True,
                                 dtype=np.float32, min_df=2)
    matrix = vectorizer.fit_transform(data.docs)
    transform = TruncatedSVD(n_components=dimensions, n_iter=5, random_state=42)
    with threadpool_limits(limits=4):
        docs = transform.fit_transform(matrix)
        queries = transform.transform(vectorizer.transform(data.queries))
    return docs, queries, {"kind": "lexical_cpu_diagnostic", "model": "TFIDF+TruncatedSVD",
                           "dimensions": dimensions, "seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MINILM, help=f"HF model ID or local directory (MPNet: {MPNET})")
    parser.add_argument("--revision", help="HF commit hash for reproducibility")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--lexical-smoke", type=int, metavar="DIMENSIONS")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Use a new cache path: {args.out}")
    if args.batch < 1 or (args.max_length is not None and args.max_length < 1):
        parser.error("Batch and maximum length must be positive")
    torch.set_num_threads(4)
    data = load_data(args.data, "dev")
    if args.lexical_smoke is not None:
        if args.device != "cpu" or not 2 <= args.lexical_smoke < len(data.docs):
            parser.error("Lexical diagnostic requires CPU and 2 <= dimensions < number of documents")
        docs, queries, meta = lexical(data, args.lexical_smoke)
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this Python environment")
        docs, queries, meta = dense(data, args)
    save_vectors(args.out, data, docs, queries, meta)
    print(f"{meta['kind']}: {docs.shape} documents; {queries.shape} queries -> {args.out}")


if __name__ == "__main__":
    main()

