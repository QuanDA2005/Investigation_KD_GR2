#!/usr/bin/env python3
"""Compare frozen teacher and student retrieval at query level (SciFact)."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

TEACHER = 'sentence-transformers/all-mpnet-base-v2'
STUDENT = 'sentence-transformers/all-MiniLM-L6-v2'


def load_jsonl(path):
    result = {}
    if not path.exists():
        return result
    with path.open('r', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                obj = json.loads(line)
                result[str(obj['_id'])] = obj
    return result


def escape_md(value):
    return str(value).replace('|', '\\|').replace('\n', ' ').replace('\r', ' ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--errors', default='results/D03_frozen_full_dev_error_cases.json')
    parser.add_argument('--data', default='data/scifact', help='Dataset folder containing queries.jsonl and corpus.jsonl')
    parser.add_argument('--out', default='results/D06_teacher_student_analysis', help='Output file prefix (no extension)')
    parser.add_argument('--examples', type=int, default=5, help='Number of strongest teacher/student advantage examples per group')
    args = parser.parse_args()

    source = Path(args.errors)
    if not source.is_file():
        parser.error(f'Cannot find result file: {source}')
    with source.open('r', encoding='utf-8') as stream:
        raw = json.load(stream)
    if TEACHER not in raw or STUDENT not in raw:
        parser.error('JSON must have both teacher and student model keys.')
    teacher = {str(r['query_id']): r for r in raw[TEACHER]}
    student = {str(r['query_id']): r for r in raw[STUDENT]}
    common = sorted(set(teacher) & set(student), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    if not common:
        parser.error('No shared query IDs found.')
    missing_teacher = len(set(student) - set(teacher))
    missing_student = len(set(teacher) - set(student))
    if missing_teacher or missing_student:
        print(f'WARNING: unmatched IDs: missing in teacher={missing_teacher}; missing in student={missing_student}.')

    dataset = Path(args.data)
    queries = load_jsonl(dataset / 'queries.jsonl')
    corpus = load_jsonl(dataset / 'corpus.jsonl')
    if not queries:
        print(f'WARNING: no query text found at {dataset / "queries.jsonl"}; reporting query IDs only.')
    if not corpus:
        print(f'WARNING: no corpus found at {dataset / "corpus.jsonl"}; reporting document IDs only.')

    rows = []
    for qid in common:
        t = teacher[qid]
        s = student[qid]
        t_ndcg = float(t['ndcg10'])
        s_ndcg = float(s['ndcg10'])
        delta = t_ndcg - s_ndcg
        category = 'teacher_better' if delta > 1e-10 else ('student_better' if delta < -1e-10 else 'tie')
        gold = [str(i) for i in t['positive_ids']]
        s_gold = [str(i) for i in s['positive_ids']]
        if set(gold) != set(s_gold):
            raise ValueError(f'Inconsistent gold IDs for query {qid}: {gold} vs {s_gold}')
        top_t = [str(i) for i in t['top10']]
        top_s = [str(i) for i in s['top10']]
        gold_set = set(gold)
        rows.append({
            'query_id': qid,
            'query_text': queries.get(qid, {}).get('text', ''),
            'teacher_ndcg10': t_ndcg,
            'student_ndcg10': s_ndcg,
            'delta_teacher_minus_student': delta,
            'category': category,
            'gold_ids': ';'.join(gold),
            'teacher_gold_in_top10': len(gold_set & set(top_t)),
            'student_gold_in_top10': len(gold_set & set(top_s)),
            'teacher_top10_ids': ';'.join(top_t),
            'student_top10_ids': ';'.join(top_s),
        })

    n = len(rows)
    counts = {group: sum(r['category'] == group for r in rows) for group in ('teacher_better','student_better','tie')}
    avg_teacher = mean(r['teacher_ndcg10'] for r in rows)
    avg_student = mean(r['student_ndcg10'] for r in rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out.with_suffix('.csv')
    with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        '# Phân tích Teacher vs Student (frozen pretrained)',
        '',
        f'- Nguồn: `{source}`',
        f'- Số query ghép được: **{n}**',
        f'- Teacher tốt hơn: **{counts["teacher_better"]}** ({100 * counts["teacher_better"] / n:.1f}%)',
        f'- Student tốt hơn: **{counts["student_better"]}** ({100 * counts["student_better"] / n:.1f}%)',
        f'- Bằng nhau: **{counts["tie"]}** ({100 * counts["tie"] / n:.1f}%)',
        f'- Trung bình nDCG@10 teacher: **{avg_teacher:.6f}**',
        f'- Trung bình nDCG@10 student: **{avg_student:.6f}**',
        f'- Chênh lệch teacher − student: **{avg_teacher - avg_student:+.6f}**',
        '',
        'Các nhóm chỉ dựa trên nDCG@10 từng query. Bằng nhau không đồng nghĩa top-10 giống nhau.',
        'Phân tích trước KD; không suy ra tác động nhân quả của distillation.',
        '',
    ]

    def render_examples(title, subset, descending):
        lines.extend([f'## {title}', ''])
        if not subset:
            lines.extend(['Không có query nào trong nhóm này.', ''])
            return
        ranked = sorted(subset, key=lambda x: x['delta_teacher_minus_student'], reverse=descending)
        for r in ranked[:max(0, args.examples)]:
            qid = r['query_id']
            t = teacher[qid]
            s = student[qid]
            gold_set = set(str(i) for i in t['positive_ids'])
            lines.extend([
                f'### Query {qid}',
                '',
                f'**Query:** {escape_md(r["query_text"]) or "[Không tìm thấy query text]"}',
                '',
                f'**nDCG@10:** teacher={r["teacher_ndcg10"]:.4f}, student={r["student_ndcg10"]:.4f}, Δ={r["delta_teacher_minus_student"]:+.4f}',
                '',
                f'**Gold IDs:** {", ".join(sorted(gold_set))}',
                '',
            ])
            for gid in sorted(gold_set):
                d = corpus.get(gid, {})
                title_doc = d.get('title', '')
                lines.append(f'- Gold `{gid}`: {escape_md(title_doc)[:200] or "[Không có tiêu đề]"}')
            lines.extend(['', '| Rank | Teacher doc | Correct? | Student doc | Correct? |', '|---:|---|:---:|---|:---:|'])
            t_top = [str(x) for x in t['top10']]
            s_top = [str(x) for x in s['top10']]
            for idx in range(max(len(t_top), len(s_top))):
                a = t_top[idx] if idx < len(t_top) else ''
                b = s_top[idx] if idx < len(s_top) else ''
                lines.append(f'| {idx+1} | `{a}` | {"✓" if a in gold_set else ""} | `{b}` | {"✓" if b in gold_set else ""} |')
            lines.append('')

    render_examples('Teacher tốt hơn nhiều nhất', [r for r in rows if r['category']=='teacher_better'], True)
    render_examples('Student tốt hơn nhiều nhất', [r for r in rows if r['category']=='student_better'], False)
    md_path = out.with_suffix('.md')
    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(f'Shared queries: {n}')
    print(f'Teacher better: {counts["teacher_better"]}; Student better: {counts["student_better"]}; Ties: {counts["tie"]}')
    print(f'Mean nDCG@10: teacher={avg_teacher:.6f}; student={avg_student:.6f}; delta={avg_teacher-avg_student:+.6f}')
    print(f'Saved: {csv_path}')
    print(f'Saved: {md_path}')

if __name__ == '__main__':
    main()
