"""READ-ONLY audit of projected SFT and output-MSE KD checkpoints.

Compare numerical weights, embeddings, local rankings, and stored full-dev
rankings. This does NOT train or modify either model.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def load_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def tensor_stats(a, b):
    import torch
    keys_a, keys_b = set(a), set(b)
    shared = sorted(keys_a & keys_b)
    n_changed, sq, n, max_abs = 0, 0.0, 0, 0.0
    largest = []
    for key in shared:
        x, y = a[key].detach().cpu(), b[key].detach().cpu()
        if x.shape != y.shape:
            largest.append((key, 'MISMATCH_SHAPE'))
            continue
        if not torch.is_floating_point(x):
            changed = not torch.equal(x, y)
            dmax, dsq = float(changed), float(changed)
        else:
            delta = (x.double() - y.double()).abs()
            dmax = float(delta.max().item()) if delta.numel() else 0.0
            dsq = float(delta.square().sum().item())
            changed = dmax > 0
        n_changed += int(changed)
        n += x.numel()
        sq += dsq
        max_abs = max(max_abs, dmax)
        largest.append((key, dmax))
    largest.sort(key=lambda z: float(z[1]) if isinstance(z[1], float) else -1, reverse=True)
    return {
        'shared_tensors': len(shared), 'changed_tensors': n_changed,
        'only_sft': sorted(keys_a - keys_b), 'only_kd': sorted(keys_b - keys_a),
        'max_abs_weight_difference': max_abs,
        'weight_rmse': (sq / n) ** 0.5 if n else None,
        'largest_parameter_differences': [{'name': k, 'max_abs_diff': v} for k, v in largest[:12]],
    }


def get_error_case_errors(path, model_suffix):
    if not Path(path).exists():
        return None, f'Missing {path}'
    data = load_json(path)
    if not isinstance(data, dict):
        return None, 'Per-query JSON not a dictionary'
    key = next((k for k in data if str(k).replace('\\', '/').rstrip('/').endswith(model_suffix.replace('\\', '/'))), None)
    if key is None:
        return None, f'Model {model_suffix} not found in keys: {list(data)}'
    return {str(r['query_id']): r for r in data[key]}, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sft', default='results/D07_sft20_projected/student')
    ap.add_argument('--kd', default='results/W2_output_mse20/student')
    ap.add_argument('--sft-errors', default='results/D07_sft20_error_cases.json')
    ap.add_argument('--kd-errors', default='results/W2_kd20_error_cases.json')
    ap.add_argument('--data', default='data')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n-queries', type=int, default=12)
    ap.add_argument('--n-docs', type=int, default=64)
    ap.add_argument('--out', default='results/D08_AUDIT_output_mse')
    args = ap.parse_args()
    if args.n_queries < 1 or args.n_docs < 2:
        ap.error('--n-queries >= 1 and --n-docs >= 2 are required')
    for path in [args.sft, args.kd]:
        if not (Path(path) / 'modules.json').is_file():
            raise FileNotFoundError(f'Checkpoint missing or not a SentenceTransformer: {path}')

    import torch
    from sentence_transformers import SentenceTransformer
    from common import load_scifact
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; use --device cpu')

    docs, queries, qrels = load_scifact(args.data, split='train', subset='dev')
    qids = sorted(queries)[:args.n_queries]
    dids = sorted(docs)[:args.n_docs]
    a = SentenceTransformer(args.sft, device=args.device).eval()
    b = SentenceTransformer(args.kd, device=args.device).eval()
    if a.get_sentence_embedding_dimension() != b.get_sentence_embedding_dimension():
        raise ValueError('Embedding dimensions differ. Cannot compare pointwise output.')
    print('[AUDIT 1] Read-only checkpoint comparison')
    print('SFT:', args.sft, '\nKD :', args.kd)
    print('output dimension:', a.get_sentence_embedding_dimension())
    weights = tensor_stats(a.state_dict(), b.state_dict())
    print('changed state tensors:', weights['changed_tensors'], '/', weights['shared_tensors'])
    print('maximum absolute weight difference:', weights['max_abs_weight_difference'])

    def encode(m, strings):
        return np.asarray(m.encode(strings, normalize_embeddings=True,
                                   batch_size=8, convert_to_numpy=True,
                                   show_progress_bar=False), dtype=np.float32)
    q_a, q_b = encode(a, [queries[k] for k in qids]), encode(b, [queries[k] for k in qids])
    d_a, d_b = encode(a, [docs[k] for k in dids]), encode(b, [docs[k] for k in dids])
    def norm_stats(x, y):
        diff = x.astype(np.float64) - y.astype(np.float64)
        return {
            'shape': list(x.shape), 'max_abs': float(np.max(np.abs(diff))),
            'rmse': float(np.sqrt(np.mean(diff ** 2))),
            'mean_cosine_between_versions': float(np.mean(np.sum(x * y, axis=1))),
        }
    scores_a, scores_b = q_a @ d_a.T, q_b @ d_b.T
    order_a = np.argsort(-scores_a, axis=1)
    order_b = np.argsort(-scores_b, axis=1)
    order_changed = int(np.count_nonzero(np.any(order_a[:, :10] != order_b[:, :10], axis=1)))
    qa, err_a = get_error_case_errors(args.sft_errors, 'D07_sft20_projected/student')
    qb, err_b = get_error_case_errors(args.kd_errors, 'W2_output_mse20/student')
    full_dev = {'available': qa is not None and qb is not None, 'warnings': [x for x in (err_a, err_b) if x]}
    if qa is not None and qb is not None:
        common = sorted(set(qa) & set(qb))
        full_dev.update({
            'paired_queries': len(common),
            'changed_top10_order': sum(qa[k]['top10'] != qb[k]['top10'] for k in common),
            'changed_top10_membership': sum(set(qa[k]['top10']) != set(qb[k]['top10']) for k in common),
            'changed_ndcg10': sum(abs(float(qa[k]['ndcg10']) - float(qb[k]['ndcg10'])) > 1e-10 for k in common)
        })
    report = {
        'source': {'sft': args.sft, 'kd': args.kd, 'dev_subset': 'train hash dev',
                   'sft_errors': args.sft_errors, 'kd_errors': args.kd_errors},
        'weights': weights,
        'query_embeddings': norm_stats(q_a, q_b),
        'document_embeddings': norm_stats(d_a, d_b),
        'sample_scores': {'n_queries': len(qids), 'n_docs': len(dids),
                          'max_abs_difference': float(np.max(np.abs(scores_a - scores_b))),
                          'rmse': float(np.sqrt(np.mean((scores_a - scores_b) ** 2))),
                          'changed_top10_order_queries': order_changed},
        'full_dev_rankings': full_dev,
        'interpretation_note': 'Same nDCG does not imply identical weights, embeddings, scores, or rankings. Diagnostic samples are NOT a new benchmark.'
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    md = ['# Kiểm toán Output MSE so với SFT + projection', '',
          'Chỉ đọc checkpoint và dữ liệu; không huấn luyện hoặc cập nhật tham số.', '',
          f"- Số tensor tham số thay đổi: **{weights['changed_tensors']}/{weights['shared_tensors']}**",
          f"- Chênh lệch trọng số lớn nhất: **{weights['max_abs_weight_difference']:.9g}**",
          f"- RMSE embedding query: **{report['query_embeddings']['rmse']:.9g}**",
          f"- RMSE embedding document: **{report['document_embeddings']['rmse']:.9g}**",
          f"- Trên {len(qids)} query / {len(dids)} doc lấy mẫu: số query đổi thứ tự top-10: **{order_changed}**", '']
    if full_dev['available']:
        md += [f"- Trên **{full_dev['paired_queries']}** query full dev: đổi thứ tự top-10: **{full_dev['changed_top10_order']}**; đổi tập top-10: **{full_dev['changed_top10_membership']}**; đổi nDCG: **{full_dev['changed_ndcg10']}**."]
    else:
        md += ['- Chưa ghép được full-dev per-query: ' + '; '.join(full_dev['warnings'])]
    md += ['', '**Không suy ra KD có ích/vô ích chỉ từ phép kiểm này.**']
    out.with_suffix('.md').write_text('\n'.join(md)+'\n', encoding='utf-8')
    print('Sample query embedding RMSE:', report['query_embeddings']['rmse'])
    print('Sample top10 changes:', order_changed, '/', len(qids))
    print('Full-dev:', full_dev)
    print('Saved:', out.with_suffix('.json'), 'and', out.with_suffix('.md'))


if __name__ == '__main__':
    main()
