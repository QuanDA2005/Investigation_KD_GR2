"""Offline SciFact PCA diagnostic with the historical D07_sft20 MiniLM checkpoint.

The small adapter covers the exact archived BERT architecture and tokenizer.
The probe checks full-width ranks against the archive before using its scores.
Use the main experiment entry point with Sentence Transformers for new runs.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F


CHECKPOINT = 'results/D07_sft20/student/'
SPECIALS = re.compile(r'(\[(?:PAD|UNK|CLS|SEP|MASK)\])')


def clean(text):
    for char in text:
        category = unicodedata.category(char)
        if char.isspace():
            yield ' '
        elif category[0] == 'P' or 33 <= ord(char) <= 47 or 58 <= ord(char) <= 64 or 91 <= ord(char) <= 96 or 123 <= ord(char) <= 126:
            yield ' ' + char + ' '
        elif category not in ('Cc', 'Cf') and char != '\ufffd':
            if 'CJK UNIFIED IDEOGRAPH' in unicodedata.name(char, '') or 'CJK COMPATIBILITY IDEOGRAPH' in unicodedata.name(char, ''):
                yield ' ' + char + ' '
            else:
                yield char


def encode_ids(text, vocab, max_length):
    ids = [vocab['[CLS]']]
    for part in SPECIALS.split(text):
        if SPECIALS.fullmatch(part):
            ids.append(vocab[part])
            continue
        normalized = ''.join(c for c in unicodedata.normalize('NFD', part.lower()) if unicodedata.category(c) != 'Mn')
        for token in ''.join(clean(normalized)).split():
            ids.extend(wordpiece(token, vocab))
    return ids[:max_length - 1] + [vocab['[SEP]']]


def wordpiece(token, vocab):
    unknown = [vocab['[UNK]']]
    if len(token) > 100:
        return unknown
    ids = []
    start = 0
    while start < len(token):
        prefix = '##' if start else ''
        for end in range(len(token), start, -1):
            candidate = vocab.get(prefix + token[start:end])
            if candidate is not None:
                ids.append(candidate)
                start = end
                break
        else:
            return unknown
    return ids


def read_checkpoint(archive):
    with ZipFile(archive) as z:
        def load_json(name):
            return json.loads(z.read(CHECKPOINT + name))

        config = load_json('config.json')
        pooling = load_json('1_Pooling/config.json')
        tokenizer = load_json('tokenizer.json')
        if (config['architectures'] != ['BertModel'] or config['hidden_act'] != 'gelu'
                or config['position_embedding_type'] != 'absolute' or pooling['pooling_mode'] != 'mean'
                or tokenizer['model']['type'] != 'WordPiece' or tokenizer['padding']['pad_id'] != 0):
            raise ValueError('Only the archived D07_sft20 configuration is supported')
        buffer = bytearray(z.read(CHECKPOINT + 'model.safetensors'))
    header_length = struct.unpack_from('<Q', buffer)[0]
    header = json.loads(buffer[8:8 + header_length])
    weights = {}
    for key, info in header.items():
        if key == '__metadata__':
            continue
        if info['dtype'] != 'F32':
            raise ValueError(f'Unexpected tensor dtype for {key}')
        begin, end = info['data_offsets']
        weights[key] = torch.frombuffer(
            buffer, dtype=torch.float32, count=(end - begin) // 4, offset=8 + header_length + begin
        ).view(info['shape'])
    return config, weights, tokenizer['model']['vocab'], tokenizer['truncation']['max_length']


def bert(ids, config, weights):
    width, heads = config['hidden_size'], config['num_attention_heads']

    def norm(x, prefix):
        return F.layer_norm(x, (width,), weights[prefix + '.weight'], weights[prefix + '.bias'], config['layer_norm_eps'])

    def linear(x, prefix):
        return F.linear(x, weights[prefix + '.weight'], weights[prefix + '.bias'])

    def split_heads(x):
        return x.unflatten(-1, (heads, width // heads)).transpose(1, 2)

    attended = ids.ne(config['pad_token_id'])
    embedding = (
        F.embedding(ids, weights['embeddings.word_embeddings.weight'])
        + weights['embeddings.position_embeddings.weight'][:ids.shape[1]]
        + weights['embeddings.token_type_embeddings.weight'][0]
    )
    x = norm(embedding, 'embeddings.LayerNorm')
    for layer in range(config['num_hidden_layers']):
        base = f'encoder.layer.{layer}'
        query, key, value = (split_heads(linear(x, f'{base}.attention.self.{kind}')) for kind in ('query', 'key', 'value'))
        attention = F.scaled_dot_product_attention(query, key, value, attn_mask=attended[:, None, None, :])
        attention = attention.transpose(1, 2).flatten(-2)
        y = norm(x + linear(attention, base + '.attention.output.dense'), base + '.attention.output.LayerNorm')
        feedforward = F.gelu(linear(y, base + '.intermediate.dense'))
        x = norm(y + linear(feedforward, base + '.output.dense'), base + '.output.LayerNorm')
    return F.normalize((x * attended[..., None]).sum(1) / attended.sum(1, keepdim=True))


@torch.inference_mode()
def embed(texts, config, weights, vocab, max_length, batch):
    tokens = [encode_ids(text, vocab, max_length) for text in texts]
    lengths = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    embeds = torch.empty(len(tokens), config['hidden_size'])
    for begin in range(0, len(tokens), batch):
        rows = lengths[begin:begin + batch]
        longest = max(len(tokens[i]) for i in rows)
        ids = torch.tensor([tokens[i] + [0] * (longest - len(tokens[i])) for i in rows])
        embeds[rows] = bert(ids, config, weights)
        if begin % (batch * 25) == 0:
            print(f'Encoded {begin + len(rows)}/{len(tokens)} texts', flush=True)
    return embeds


def data(full_review):
    with ZipFile(full_review) as z:
        docs_raw = [json.loads(row) for row in z.read('./data/scifact/corpus.jsonl').splitlines() if row]
        queries_raw = [json.loads(row) for row in z.read('./data/scifact/queries.jsonl').splitlines() if row]
        docs = {record['_id']: (record['title'] + ' ' + record['text']).strip() for record in docs_raw}
        queries = {record['_id']: record['text'] for record in queries_raw}
        qrels = {}
        with z.open('./data/scifact/qrels/train.tsv') as f:
            for row in csv.DictReader(io.TextIOWrapper(f, 'utf-8'), delimiter='\t'):
                if int(row['score']) > 0:
                    qrels.setdefault(row['query-id'], set()).add(row['corpus-id'])
        histories = json.loads(z.read('./results/D07_sft20_error_cases.json'))
    archived = histories['results\\D07_sft20\\student']
    expected_dev = {qid for qid in qrels if int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16) % 5 == 0}
    if set(row['query_id'] for row in archived) != expected_dev:
        raise ValueError('Archived run query IDs differ from the expected custom dev')
    ids = sorted(docs)
    qids = sorted(qrels)
    return ids, [docs[did] for did in ids], qids, [queries[qid] for qid in qids], qrels, archived


def ndcg(top, gold):
    discount = 1 / np.log2(np.arange(2, 12))
    return (discount * np.isin(top, list(gold))).sum() / discount[:min(len(gold), 10)].sum()


def summarize(scores, compressed, reference_ranks, query_ids, qrels, doc_ids):
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    gold = [{d_idx[did] for did in qrels[qid]} for qid in query_ids]
    compressed_ranks = np.argsort(-compressed.numpy(), axis=1, kind='stable')[:, :10]
    reference_ndcg = [ndcg(x[:10], y) for x, y in zip(reference_ranks, gold)]
    compressed_ndcg = [ndcg(x, y) for x, y in zip(compressed_ranks, gold)]
    overlap = [len(set(x[:10]) & set(y)) / 10 for x, y in zip(reference_ranks, compressed_ranks)]
    boundary = torch.from_numpy(reference_ranks[:, 7:13].copy())
    margins = scores.gather(1, boundary)
    wide = margins[:, :3, None] - margins[:, None, 3:]
    margins = compressed.gather(1, boundary)
    narrow = margins[:, :3, None] - margins[:, None, 3:]
    valid = wide > 0
    flip = valid & (narrow <= 0)
    helpful, harmful = 0, 0
    for row, (inside, outside) in enumerate(zip(reference_ranks[:, 7:10], reference_ranks[:, 10:13])):
        for i, a in enumerate(inside):
            for j, b in enumerate(outside):
                if flip[row, i, j]:
                    helpful += b in gold[row] and a not in gold[row]
                    harmful += a in gold[row] and b not in gold[row]
    return {
        'query_count': len(query_ids),
        'full_ndcg_at_10': float(np.mean(reference_ndcg)),
        'compressed_ndcg_at_10': float(np.mean(compressed_ndcg)),
        'top10_mean_overlap': float(np.mean(overlap)),
        'queries_with_any_flip_or_tie': int(flip.flatten(1).any(1).sum()),
        'adjacent_boundary_pair_flip_or_tie_count': int(flip.sum()),
        'reference_ordered_pair_count': int(valid.sum()),
        'flip_displaces_known_positive_with_unjudged': harmful,
        'flip_advances_known_positive_over_unjudged': helpful,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full-review', required=True, type=Path)
    cli.add_argument('--checkpoint-archive', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--batch', type=int, default=16)
    cli.add_argument('--threads', type=int, default=6)
    cli.add_argument('--cache', type=Path, help='Optional compatible cache for a new experiment with this historical checkpoint')
    cli.add_argument('--data-dir', type=Path, help='Extracted data matching --full-review, required when exporting --cache')
    args = cli.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    doc_ids, documents, qids, queries, qrels, archived = data(args.full_review)
    info = read_checkpoint(args.checkpoint_archive)
    if args.cache:
        if not args.data_dir or args.cache.exists():
            cli.error('--cache requires --data-dir and a new cache path')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gr2_data import load_data, save_vectors
        aligned = load_data(args.data_dir, 'dev')
        if aligned.doc_ids != doc_ids or aligned.docs != documents:
            raise ValueError('Extracted indexed documents differ from the historical input archive')
        all_query_vec = embed(aligned.queries, *info, args.batch)
        all_query_idx = {qid: i for i, qid in enumerate(aligned.query_ids)}
        positions = [all_query_idx[qid] for qid in qids]
        if [aligned.queries[i] for i in positions] != queries:
            raise ValueError('Extracted train query texts differ from historical examples')
        query_vec = all_query_vec[positions]
    else:
        query_vec = embed(queries, *info, args.batch)
    doc_vec = embed(documents, *info, args.batch)
    full = query_vec @ doc_vec.T
    full_rank = np.argsort(-full.numpy(), axis=1, kind='stable')[:, :13]
    qid_idx = {qid: i for i, qid in enumerate(qids)}
    reference_order = sum([doc_ids[j] for j in full_rank[qid_idx[row['query_id']], :10]] == row['top10'] for row in archived)
    reference_sets = sum(set(doc_ids[j] for j in full_rank[qid_idx[row['query_id']], :10]) == set(row['top10']) for row in archived)
    dev_set = {row['query_id'] for row in archived}
    if reference_sets < len(archived) * .99:
        raise RuntimeError(f'Full-width replay references only {reference_sets}/{len(archived)} exact top-10 sets')
    print(f'Full-width replay: {reference_order}/{len(archived)} exact top-10 orders', flush=True)
    center = doc_vec.mean(0)
    centered = doc_vec - center
    _, axes = torch.linalg.eigh(centered.T @ centered)
    validation = {
        'same_top10_order': reference_order,
        'same_top10_set': reference_sets,
        'archived_custom_dev_queries': len(archived),
    }
    results = {
        'scope': 'CPU inference of historical D07_sft20 MiniLM checkpoint, not the pristine pretrained MiniLM reference. Full BEIR SciFact corpus, train-fit and custom dev only. PCA fitted label-free on indexed corpus. No new model training.',
        'documents': len(doc_ids),
        'full_width_replay': validation,
        'widths': {},
    }
    for width in (64, 128):
        projection = axes[:, -width:]
        q = F.normalize((query_vec - center) @ projection)
        d = F.normalize(centered @ projection)
        small = q @ d.T
        splits = {'fit': [i for i, qid in enumerate(qids) if qid not in dev_set], 'dev': [i for i, qid in enumerate(qids) if qid in dev_set]}
        results['widths'][width] = {
            name: summarize(full[indices], small[indices], full_rank[indices], [qids[i] for i in indices], qrels, doc_ids)
            for name, indices in splits.items()
        }
    results['elapsed_seconds_including_cpu_encoding'] = time.perf_counter() - start
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
        f.write('\n')
    if args.cache:
        save_vectors(args.cache, aligned, doc_vec.numpy(), all_query_vec.numpy(), {
            'kind': 'archived_checkpoint_diagnostic',
            'model': 'GR2 historical D07_sft20 MiniLM (20 SFT updates, seed 42)',
            'max_seq_length': info[-1],
            'full_width_replay': validation,
        })


if __name__ == '__main__':
    main()
