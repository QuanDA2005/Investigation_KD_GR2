"""Build an evidence-aware Vietnamese GR2 progress report from REAL artifacts.

Missing experiments are clearly marked CHUA CHAY. Never creates a fake metric.
"""
import argparse
import json
from pathlib import Path
from datetime import date


def read(path):
    p=Path(path)
    return json.loads(p.read_text(encoding='utf8')) if p.is_file() else None


def fmt(v):
    return f'{float(v):.5f}' if isinstance(v,(float,int)) else 'Chưa chạy'


def build(root):
    results=root/'results'
    frozen=read(results/'D03_frozen_full_dev.json')
    bm25=read(results/'D04_bm25_full_dev.json')
    teacher_audit=read(results/'extended/audit_frozen_teacher_student.json')
    pools=read(results/'extended/negative_pool_audit.json')
    index=read(results/'next_round/index_budget.json')
    layer=read(results/'extended/layer_drop_probe.json')
    multiseed=read(results/'extended/multiseed.json')
    comparisons=(sorted((results/'next_round').glob('comparison_*steps_seed*.json')) if (results/'next_round').is_dir() else [])
    comparisons+=sorted((results/'extended').glob('comparison_*steps_seed*.json')) if (results/'extended').is_dir() else []
    out=['# BÁO CÁO TIẾN ĐỘ GR2 — EVIDENCE-DRIVEN KD / MODEL COMPRESSION','',
         '**Phạm vi:** SciFact custom dev (169 queries, derived from train); chưa dùng official test để chọn method.','',
         '**Quy tắc:** chỉ đưa số thực sự có trong artifact; các hạng mục khác ghi "Chưa chạy".','',
         '## 1. Vấn đề & Motivation','',
         'Embedding KD cần được đánh giá không chỉ theo loss giảm mà theo retrieval quality, teacher reliability, training efficiency và resource budget. Các nghiên cứu TALAS và EMO gợi ý những chiến lược teacher supervision khác nhau; mục tiêu hiện tại là kiểm định vấn đề trước khi đề xuất method mới.','',
         '## 2. Các kết quả đã có','',
         '| Setting | nDCG@10 | Recall@10 |', '|---|---:|---:|']
    if isinstance(frozen,list):
        for x in frozen:
            out.append(f"| {x.get('model','Unknown')} | {fmt(x.get('ndcg@10'))} | {fmt(x.get('recall@10'))} |")
    else:out.append('| Frozen MPNet / MiniLM | Chưa chạy | Chưa chạy |')
    if isinstance(bm25,dict):
        out.append(f"| BM25 | {fmt(bm25.get('ndcg@10'))} | {fmt(bm25.get('recall@10'))} |")
    out+=['','**Historical pilot:** 20-step SFT/KD chỉ là kiểm thử khả thi, không đại diện full training; đối chiếu báo cáo GR2_SFT_KD_SO_SANH_20steps_seed42.md trước khi trích số.','',
       '## 3. Teacher reliability và failure analysis','']
    if teacher_audit:
        v=teacher_audit['summary'];out.append(f"Teacher−Student ΔnDCG@10 = {fmt(v['mean_teacher_minus_student_ndcg10'])}; paired-query CI95 = {v['paired_query_bootstrap_ci95']}; counts = {v['counts']}.")
    else:out.append('**Chưa chạy:** scripts/20_teacher_student_audit.py.')
    out+=['','## 4. Negative-pool audit','']
    out.append(f"Audit result: `{json.dumps(pools,ensure_ascii=False)[:900]}`" if pools else '**Chưa chạy:** scripts/21_negative_pool_audit.py.')
    out+=['','## 5. Matched training comparisons','']
    if not comparisons:out.append('**Chưa chạy:** matched SFT vs KD at 100/300 steps, same seed and pool.')
    else:
        for path in comparisons:
            obj=read(path)
            if not obj:continue
            out.extend([f'### {path.name}', '', '| Method | nDCG@10 | Δ vs SFT |','|---|---:|---:|'])
            for method,metric in obj['models'].items():
                ndcg=metric.get('ndcg@10',metric.get('ndcg10'))
                sliceval=next((r['delta_ndcg10_vs_matched_sft'] for r in obj['per_group'] if r['method']==method and r['group']=='all'),None)
                out.append(f'| {method} | {fmt(ndcg)} | {fmt(sliceval)} |')
            out.append('')
    out+=['','## 6. Stability across seeds','']
    if multiseed:
        for k,v in multiseed['methods'].items():out.append(f"- {k}: mean Δ {fmt(v['mean_delta_ndcg10'])}, seed SD {fmt(v['sample_std_across_seed_deltas'])}, n={v['n_seeds']}.")
    else:out.append('**Chưa chạy:** scripts/26_multiseed_summary.py after 2–3 comparable seeds.')
    out+=['','## 7. Compression under resource budgets','']
    if index:
        out+=['','### Index/vector storage (NOT encoder pruning)','', '| Probe | nDCG@10 | Index MiB |','|---|---:|---:|']
        for x in index['results']:out.append(f"| {x['method']} | {fmt(x.get('ndcg@10'))} | {x.get('index_MiB','?')} |")
    else:out.append('**Chưa chạy:** scripts/18_index_budget_probe.py.')
    if layer:
        out+=['','### Encoder depth ablation (no recovery training)','', '| Kept layers | Policy | Params | nDCG@10 |','|---:|---|---:|---:|']
        for x in layer['results']:out.append(f"| {x['layers_kept']} | {x['policy']} | {x['parameters_remaining']} | {fmt(x.get('ndcg@10'))} |")
    else:out.append('**Chưa chạy:** scripts/28_layer_drop_probe.py.')
    out+=['','## 8. Limitations & threats to validity','',
        '- Custom SciFact dev 169 queries; no independent external dataset or official test result yet.',
        '- Teacher may be wrong for some queries; missing qrels create unknown false negatives.',
        '- Paired query-bootstrap does not capture training-seed variability.',
        '- Hard negative selection, KL/pairwise KD, selective weighting and gradient projection have prior work.',
        '- Index vector bytes ignore ANN overhead; layer drop is NOT optimized structured pruning.',
        '', '## 9. Next hypotheses — without novelty claims','',
        'H1: reliability-gated teacher KD > matched full KL and SFT under the same mined candidate set.',
        '', 'H2: gradient conflict reduction changes retrieval effectiveness, not just training gradients.',
        '', 'H3: ranking-oriented pairwise supervision is preferable to listwise KL for queries where teacher actually outranks student.',
        '', 'H4: for a fixed encoder/index memory budget, ranking loss is concentrated in identifiable query slices.',
        '', '## 10. Questions for advisor','',
        '1. Em nên ưu tiên teacher-signal reliability hay model-depth/index budget làm problem chính?',
        '2. Lab hiện đã có code/reproduction TALAS, EMO, MIPIC hoặc SUGAR nào để so matched baseline?',
        '3. Điều kiện latency/memory/compute thực tế mà thầy muốn đánh giá là gì?',
        '', '**STATUS:** Chưa chọn đề tài cuối cùng; chưa có đóng góp novelty được xác nhận.']
    return '\n'.join(out)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--out',default='results/extended/GR2_BAO_CAO_TIEN_DO_TU_DONG.md')
    a=p.parse_args()
    text=build(Path(a.root))
    dest=Path(a.root)/a.out;dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(text,encoding='utf8');print('Saved',dest)

if __name__=='__main__':main()
