#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare pretrained/SFT/KD retrieval on the SAME dev queries; paired diagnostics.

Only uses real JSON result files. Does not train models or fabricate missing metrics.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

TEACHER = 'sentence-transformers/all-mpnet-base-v2'
STUDENT = 'sentence-transformers/all-MiniLM-L6-v2'


def read(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def err_path(eval_path):
    return Path(str(Path(eval_path).with_suffix('')) + '_error_cases.json')


def label_of(model):
    s = str(model)
    if s == TEACHER:
        return 'Teacher MPNet (pretrained)'
    if s == STUDENT:
        return 'Student MiniLM (pretrained)'
    if 'D07_sft' in s:
        return 'SFT + projection' if 'projected' in s else 'SFT'
    for method in ('score_kd', 'relation_kd', 'output_mse'):
        if method in s:
            return method
    return s


def family_of(model):
    s = str(model)
    if s == TEACHER:
        return 'teacher_frozen'
    if s == STUDENT:
        return 'student_frozen'
    if 'D07_sft' in s:
        return 'sft_projection' if 'projected' in s else 'sft'
    if 'kd' in s or 'mse' in s:
        return 'kd'
    return 'unknown'


def percentiles(values, prob):
    ordered = sorted(values)
    p = (len(ordered)-1)*prob
    lo = int(p)
    hi = min(lo+1, len(ordered)-1)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(p-lo)


def bootstrap_ci(diff, seed=42, samples=3000):
    if not diff:
        return None, None
    rng = random.Random(seed)
    n = len(diff)
    draws = [sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)]
    return percentiles(draws, 0.025), percentiles(draws, 0.975)


def index_errors(path, model):
    source = read(path)
    if not isinstance(source, dict) or model not in source:
        raise ValueError(f'Không tìm thấy model {model!r} trong {path}. Có: {list(source)[:8] if isinstance(source, dict) else type(source)}')
    rows = source[model]
    result = {str(x['query_id']): x for x in rows}
    if len(result) != len(rows):
        raise ValueError(f'Query ID lặp trong {path}, model={model}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen', default='results/D03_frozen_full_dev.json')
    p.add_argument('--bm25', default='results/D04_bm25_full_dev.json')
    p.add_argument('--errors', default='results/D03_frozen_full_dev_error_cases.json')
    p.add_argument('--evaluations', nargs='+', required=True,
                   help='Một hoặc nhiều JSON đánh giá SFT/KD, mỗi file là list record')
    p.add_argument('--out', default='results/GR2_SFT_KD_SO_SANH',
                   help='Tiền tố file output (.md/.csv/_groups.csv)')
    p.add_argument('--seed', type=int, default=42, help='Seed bootstrap (không phải training seed)')
    a = p.parse_args()

    frozen = read(a.frozen)
    if not isinstance(frozen, list):
        raise ValueError('Frozen JSON phải là một list chứa teacher và student')
    model_by_id = {str(x['model']): x for x in frozen}
    if TEACHER not in model_by_id or STUDENT not in model_by_id:
        raise ValueError('Frozen JSON thiếu teacher MPNet hoặc student MiniLM gốc; không đánh tráo baseline')
    base = model_by_id[STUDENT]
    n = int(base['n_queries'])
    split = (base.get('split'), base.get('subset'))
    if n != 169 or split != ('train', 'dev'):
        raise ValueError(f'Expected SciFact train/custom dev 169 queries; got n={n}, split={split}')
    errors = read(a.errors)
    if not all(k in errors for k in (STUDENT, TEACHER)):
        raise ValueError('Frozen error cases thiếu teacher/student')
    base_e = index_errors(a.errors, STUDENT)
    teach_e = index_errors(a.errors, TEACHER)
    if set(base_e) != set(teach_e) or len(base_e) != n:
        raise ValueError('IDs của frozen teacher/student không khớp 169 dev queries')
    groups = {}
    for qid in base_e:
        diff = float(teach_e[qid]['ndcg10']) - float(base_e[qid]['ndcg10'])
        groups[qid] = 'teacher_better' if diff > 1e-10 else ('student_better' if diff < -1e-10 else 'tie')

    items = []
    for entry in frozen:
        items.append((entry, Path(a.frozen)))
    if Path(a.bm25).exists():
        bm25 = read(a.bm25)
        for rec in ([bm25] if isinstance(bm25, dict) else bm25):
            if rec.get('n_queries') != n or (rec.get('split'), rec.get('subset')) != split:
                raise ValueError('BM25 khác số queries/split; không so sánh')
            items.append((rec, Path(a.bm25)))

    eval_items = []
    for file in a.evaluations:
        path = Path(file)
        if not path.is_file():
            raise FileNotFoundError('Chưa có evaluation: ' + str(path))
        recs = read(path)
        if not isinstance(recs, list):
            raise ValueError(f'{path} phải chứa list model records')
        for entry in recs:
            if int(entry.get('n_queries', -1)) != n or (entry.get('split'), entry.get('subset')) != split:
                raise ValueError(f'{entry.get("model")} không cùng dev split / n_queries')
            if int(entry.get('n_docs', -1)) != int(base.get('n_docs', -2)):
                raise ValueError(f'{entry.get("model")} có số documents khác baseline')
            items.append((entry, path))
            eval_items.append((entry, path))

    if not eval_items:
        raise ValueError('Không có SFT/KD evaluation records')

    summary_rows = []
    for r, source in items:
        model = str(r['model'])
        checkpoint = Path(model).parent
        metadata = read(checkpoint/'run.json') if (checkpoint/'run.json').is_file() else {}
        ndcg = float(r['ndcg@10'])
        summary_rows.append({
            'model_label': label_of(model), 'model': model,
            'role': family_of(model) if 'BM25' not in model else 'lexical_baseline',
            'n_queries': int(r['n_queries']), 'n_docs': r.get('n_docs', r.get('n_documents', '')),
            'ndcg@10': ndcg, 'recall@10': float(r['recall@10']),
            'delta_ndcg_vs_frozen_student': ndcg - float(base['ndcg@10']),
            'embedding_dim': r.get('embedding_dim',''), 'model_params': r.get('model_params',''),
            'cpu_p50_ms': r.get('cpu_p50_ms',''),
            'train_steps': metadata.get('steps',''), 'train_seed': metadata.get('seed',''),
            'train_method': metadata.get('method',''),
            'projection_head': metadata.get('projection_head', metadata.get('student_projection_to_teacher_dim','')),
            'train_time_seconds': metadata.get('training_time_sec',''),
            'source_json': str(source)
        })

    group_rows = []
    paired_rows = []
    for rec, path in eval_items:
        model = str(rec['model'])
        error_file = err_path(path)
        if not error_file.is_file():
            raise FileNotFoundError(f'Không có per-query errors: {error_file}; không thể chứng minh paired improvements')
        e = index_errors(error_file, model)
        if set(e) != set(base_e):
            raise ValueError(f'Query IDs của {model} không khớp frozen dev; dừng so sánh')
        deltas = {}
        for qid, row in e.items():
            if set(str(x) for x in row['positive_ids']) != set(str(x) for x in base_e[qid]['positive_ids']):
                raise ValueError(f'Gold labels khác nhau, query {qid}, model {model}')
            before = float(base_e[qid]['ndcg10'])
            after = float(row['ndcg10'])
            change = after-before
            deltas[qid] = change
            paired_rows.append({'query_id': qid, 'model': model, 'group_before_kd': groups[qid],
                                'frozen_student_ndcg10': before, 'trained_ndcg10': after,
                                'delta_trained_minus_frozen_student': change})
        for group in ('all', 'teacher_better', 'student_better', 'tie'):
            ids = sorted(deltas) if group == 'all' else sorted(k for k in deltas if groups[k] == group)
            diffs = [deltas[k] for k in ids]
            lo, hi = bootstrap_ci(diffs, seed=a.seed)
            group_rows.append({
                'model': model, 'group': group, 'n_queries': len(ids),
                'mean_delta_ndcg10': mean(diffs) if diffs else '',
                'bootstrap95_low': lo if lo is not None else '',
                'bootstrap95_high': hi if hi is not None else '',
                'n_improved': sum(x > 1e-10 for x in diffs),
                'n_worsened': sum(x < -1e-10 for x in diffs),
                'n_unchanged': sum(abs(x) <= 1e-10 for x in diffs),
            })
        paired_avg = mean(deltas.values())
        if abs(paired_avg - (float(rec['ndcg@10']) - float(base['ndcg@10']))) > 2e-5:
            raise ValueError(f'{model}: paired mean nDCG không khớp với tổng hợp. Kiểm tra pipeline metric!')

    # Primary KD-vs-supervised controls: score/relation -> SFT, output MSE -> SFT+projection.
    # This compares on the exact same query IDs and avoids claims based only on pretrained deltas.
    per_model = {}
    for rec, path in eval_items:
        per_model[family_of(rec['model']) + ':' + str(rec['model'])] = (rec, index_errors(err_path(path), str(rec['model'])))
    plain_sft = [value for name, value in per_model.items() if name.startswith('sft:')]
    proj_sft = [value for name, value in per_model.items() if name.startswith('sft_projection:')]
    vs_sft_rows = []
    for rec, path in eval_items:
        if family_of(rec['model']) != 'kd':
            continue
        chosen = proj_sft if 'output_mse' in str(rec['model']) else plain_sft
        if not chosen:
            continue
        if len(chosen) > 1:
            raise ValueError('Có nhiều SFT checkpoints cùng loại: phải chọn matched seed/config trước khi so sánh')
        control, c_errors = chosen[0]
        kd_errors = index_errors(err_path(path), str(rec['model']))
        if set(kd_errors) != set(c_errors):
            raise ValueError('KD và SFT khác query IDs')
        diffs = [float(kd_errors[q]['ndcg10']) - float(c_errors[q]['ndcg10']) for q in sorted(c_errors)]
        lo, hi = bootstrap_ci(diffs, seed=a.seed)
        ctrl_meta = read(Path(control['model']).parent / 'run.json') if (Path(control['model']).parent / 'run.json').is_file() else {}
        kd_meta = read(Path(rec['model']).parent / 'run.json') if (Path(rec['model']).parent / 'run.json').is_file() else {}
        checks = ('seed', 'steps', 'batch', 'lr', 'temperature')
        for key in checks:
            if key in kd_meta and key in ctrl_meta and kd_meta[key] != ctrl_meta[key]:
                raise ValueError(f'Không matched SFT/KD: {key} khác nhau ({kd_meta[key]} != {ctrl_meta[key]})')
        vs_sft_rows.append({'kd': rec['model'], 'matched_sft': control['model'],
                            'n_queries': len(diffs), 'mean_delta_ndcg10_kd_minus_sft': mean(diffs),
                            'bootstrap95_low': lo, 'bootstrap95_high': hi,
                            'n_kd_better': sum(x > 1e-10 for x in diffs),
                            'n_kd_worse': sum(x < -1e-10 for x in diffs),
                            'n_equal': sum(abs(x) <= 1e-10 for x in diffs)})

    prefix = Path(a.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    def write_csv(path, rows):
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_csv(prefix.with_suffix('.csv'), summary_rows)
    write_csv(Path(str(prefix)+'_groups.csv'), group_rows)
    write_csv(Path(str(prefix)+'_paired_queries.csv'), paired_rows)
    if vs_sft_rows:
        write_csv(Path(str(prefix)+'_vs_sft.csv'), vs_sft_rows)

    s = ['# Kết quả đối chứng SFT – KD (chỉ số đo thật)', '',
         '**Dữ liệu:** SciFact train → custom dev 169 queries; 5.183 documents; frozen reference không huấn luyện.',
         '**Lưu ý:** SFT 20 steps và KD 20 steps là pilot kiểm quy trình; không phải kết quả paper.',
         '**So sánh cùng steps/batch chưa bảo đảm tối ưu hyperparameters hay thống kê đa seed.**', '',
         '## Bảng retrieval metrics', '',
         '| Model | nDCG@10 | Recall@10 | Δ nDCG vs frozen student | Params | CPU p50 ms |',
         '|---|---:|---:|---:|---:|---:|']
    for row in summary_rows:
        params = f'{int(row["model_params"]):,}' if isinstance(row['model_params'], (int,float)) else '—'
        cpu = f'{float(row["cpu_p50_ms"]):.2f}' if isinstance(row['cpu_p50_ms'], (int,float)) else '—'
        s.append(f'| {row["model_label"]} | {row["ndcg@10"]:.4f} | {row["recall@10"]:.4f} | {row["delta_ndcg_vs_frozen_student"]:+.4f} | {params} | {cpu} |')
    s.extend(['', '## Phân tích paired per-query (sau train − pretrained student)', '',
              'Nhóm được xác định TRƯỚC huấn luyện từ frozen teacher–student, không dùng nhãn nhóm để train.',
              'Khoảng bootstrap chỉ là ước lượng trên tập custom dev; không thay thế test/đa seed.', '',
              '| Checkpoint | Nhóm | Số query | Δ nDCG TB | 95% paired bootstrap CI | Tăng / giảm / giữ nguyên |',
              '|---|---|---:|---:|---|---|'])
    for r in group_rows:
        s.append(f'| {label_of(r["model"])} | {r["group"]} | {r["n_queries"]} | {r["mean_delta_ndcg10"]:+.4f} | [{r["bootstrap95_low"]:+.4f}, {r["bootstrap95_high"]:+.4f}] | {r["n_improved"]} / {r["n_worsened"]} / {r["n_unchanged"]} |')
    s.extend(['', '## So sánh KD với SFT được ghép cặp', '',
              'Quan trọng hơn KD-vs-frozen: bảng dưới dùng đúng checkpoint SFT làm đối chứng.', '',
              '| KD | Control | Δ nDCG KD−SFT | 95% paired bootstrap CI | KD thắng / thua / hòa |',
              '|---|---|---:|---|---|'])
    if not vs_sft_rows:
        s.append('| Chưa đủ checkpoint ghép cặp | — | — | — | — |')
    for r in vs_sft_rows:
        s.append(f'| {label_of(r["kd"])} | {label_of(r["matched_sft"])} | {r["mean_delta_ndcg10_kd_minus_sft"]:+.4f} | [{r["bootstrap95_low"]:+.4f}, {r["bootstrap95_high"]:+.4f}] | {r["n_kd_better"]} / {r["n_kd_worse"]} / {r["n_equal"]} |')
    s.extend(['', '## Cách kết luận (KHÔNG khẳng định trước khi có số)', '',
              '- So SFT với frozen student: đó là lợi ích học từ nhãn, chưa chứng minh vai trò của teacher.',
              '- So từng KD với SFT: đó mới là kiểm định lợi ích KD bổ sung; cùng seed và ngân sách huấn luyện.',
              '- So output_mse với SFT+projection: cả hai sử dụng projection 768D; không dùng SFT 384D làm đối chứng duy nhất.',
              '- Xem nhóm `student_better` trước KD: nếu sau train giảm, có dấu hiệu tổn thất cần khảo sát, KHÔNG thể quy ngay cho KD.',
              '- Nên thêm SFT+projection, các seed khác, điều chỉnh lambda và teacher screening trước khi tuyên bố method mới.',
              '- Model có output embedding 768D không còn là 384D embedding compact ở tầng output; phải báo cáo chi phí thật.',
              '- Geometry Q–Q không tự suy ra cải thiện Q–D retrieval.', '',
              f'**Nguồn frozen:** `{a.frozen}`',
              f'**Nguồn per-query:** `{a.errors}`',
              f'**Nguồn eval:** {", ".join(f"`{x}`" for x in a.evaluations)}', ''])
    prefix.with_suffix('.md').write_text('\n'.join(s), encoding='utf-8')
    print(f'Shared queries: {n}; paired groups:', {k: list(groups.values()).count(k) for k in ('teacher_better','student_better','tie')})
    for row in summary_rows:
        print(f'{row["model_label"]}: nDCG@10={row["ndcg@10"]:.6f}, Recall@10={row["recall@10"]:.6f}, Δstudent={row["delta_ndcg_vs_frozen_student"]:+.6f}')
    for path in [prefix.with_suffix('.md'), prefix.with_suffix('.csv'), Path(str(prefix)+'_groups.csv'), Path(str(prefix)+'_paired_queries.csv')] + ([Path(str(prefix)+'_vs_sft.csv')] if vs_sft_rows else []):
        print('Saved:', path)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, FileNotFoundError) as exc:
        print('LỖI:', exc, file=sys.stderr)
        sys.exit(1)
