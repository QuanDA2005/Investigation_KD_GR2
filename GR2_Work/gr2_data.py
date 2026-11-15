"""GR2 BEIR inputs and reproducible embedding caches."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


SCIFACT_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract_scifact(archive, output):
    """Copy only allowlisted BEIR files, including archives with Windows separators."""
    if output.exists():
        raise FileExistsError(output)
    with zipfile.ZipFile(archive) as handle:
        members = {}
        for name in SCIFACT_FILES:
            matches = []
            for entry in handle.infolist():
                zip_name = entry.filename.replace("\\", "/").removeprefix("./")
                if zip_name == f"data/scifact/{name}" or zip_name.endswith(f"/data/scifact/{name}"):
                    matches.append(entry)
            if len(matches) != 1:
                raise ValueError(f"Expected one archive member for {name}; found {len(matches)}")
            members[name] = matches[0]
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            staging = Path(temp) / "scifact"
            (staging / "qrels").mkdir(parents=True)
            for name, member in members.items():
                with handle.open(member) as source, (staging / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
            staging.rename(output)


@dataclass
class Dataset:
    doc_ids: list[str]
    query_ids: list[str]
    docs: list[str]
    queries: list[str]
    fit_ids: list[str]
    eval_ids: list[str]
    fit_gold: list[list[int]]
    eval_gold: list[list[int]]
    fingerprint: dict[str, str]
    test_hash: str | None
    excluded: dict[str, list[str]]


def read_text(path, corpus=False):
    result = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["_id"]
            content = f"{row.get('title', '')} {row['text']}".strip() if corpus else row["text"]
            if not isinstance(key, str) or key in result or not content.strip():
                raise ValueError(f"Invalid or duplicate row {key!r} in {path}")
            result[key] = content
    return result


def qrels(path, queries, doc_index):
    gold = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"query-id", "corpus-id", "score"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid qrels columns in {path}")
        for row in reader:
            query, doc = row["query-id"], row["corpus-id"]
            if query not in queries or doc not in doc_index:
                raise ValueError(f"Unknown qrel IDs {query!r}, {doc!r} in {path}")
            seen.add(query)
            if int(row["score"]) > 0:
                gold.setdefault(query, set()).add(doc_index[doc])
    return {key: sorted(ids) for key, ids in gold.items()}, seen


def is_fit(qid):
    return int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16) % 5 != 0


def canonical(text):
    return " ".join(text.casefold().split())


def load_data(root, phase):
    if phase not in {"dev", "test"}:
        raise ValueError(f"Unknown phase: {phase}")
    corpus, queries = (read_text(root / name, corpus=i == 0)
                       for i, name in enumerate(SCIFACT_FILES[:2]))
    doc_ids, query_ids = sorted(corpus), sorted(queries)
    doc_index = {key: i for i, key in enumerate(doc_ids)}
    train, train_seen = qrels(root / SCIFACT_FILES[2], queries, doc_index)
    normalized = {qid: canonical(text) for qid, text in queries.items()}
    unassigned_text = {normalized[qid] for qid in set(queries).difference(train_seen)}
    original_fit = sorted(qid for qid in train if is_fit(qid))
    fit = [qid for qid in original_fit if normalized[qid] not in unassigned_text]
    excluded = {"fit_unassigned_text_duplicate": sorted(set(original_fit).difference(fit)),
                "dev_text_duplicate": []}
    eval_gold = train
    seen_text = {normalized[qid] for qid in fit}.union(unassigned_text)
    eval_ids = []
    for qid in sorted(set(train).difference(original_fit)):
        text = normalized[qid]
        if text in seen_text:
            excluded["dev_text_duplicate"].append(qid)
        else:
            eval_ids.append(qid)
            seen_text.add(text)
    test_hash = None
    if phase == "test":
        path = root / SCIFACT_FILES[3]
        eval_gold, test_seen = qrels(path, queries, doc_index)
        if train_seen.intersection(test_seen):
            raise ValueError("Official train/test query IDs overlap")
        eval_ids = sorted(eval_gold)
        test_hash = file_sha256(path)
    if not fit or not eval_ids or set(fit).intersection(eval_ids):
        raise ValueError("Expected nonempty, disjoint fit and evaluation splits")
    return Dataset(doc_ids, query_ids, [corpus[key] for key in doc_ids],
                   [queries[key] for key in query_ids], fit, eval_ids,
                   [train[key] for key in fit], [eval_gold[key] for key in eval_ids],
                   {name: file_sha256(root / name) for name in SCIFACT_FILES[:3]}, test_hash, excluded)


def save_vectors(out, data, docs, queries, meta):
    """Publish only complete caches; never replace an existing cache."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "vectors.npz"
        with staging.open("wb") as handle:
            np.savez(handle, doc_ids=data.doc_ids, query_ids=data.query_ids,
                     docs=np.asarray(docs, dtype=np.float32),
                     queries=np.asarray(queries, dtype=np.float32),
                     metadata=json.dumps({**meta, "fingerprint": data.fingerprint,
                                          "text_recipe": "title + space + abstract"}, sort_keys=True))
        load_vectors(staging, data)
        staging.rename(out)


def load_vectors(path, data):
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(str(cache["metadata"]))
        if (meta["fingerprint"] != data.fingerprint
                or cache["doc_ids"].tolist() != data.doc_ids
                or cache["query_ids"].tolist() != data.query_ids):
            raise ValueError("Cache IDs or dataset fingerprint do not match")
        docs, queries = (torch.from_numpy(cache[key]).float() for key in ("docs", "queries"))
    if (docs.ndim != 2 or queries.ndim != 2 or docs.shape[1] != queries.shape[1]
            or docs.shape[0] != len(data.doc_ids) or queries.shape[0] != len(data.query_ids)
            or any(not x.isfinite().all() or (x.norm(dim=-1) < 1e-9).any() for x in (docs, queries))):
        raise ValueError("Invalid cache shape or nonfinite/zero embedding")
    return F.normalize(docs), F.normalize(queries), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    extract_scifact(args.zip, args.out)
    data = load_data(args.out, "dev")
    print(f"{len(data.doc_ids)} documents, {len(data.fit_ids)} fit, {len(data.eval_ids)} custom-dev")


if __name__ == "__main__":
    main()

