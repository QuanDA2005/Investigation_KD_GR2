#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Safely orchestrate the existing GR2 02_train.py / 01_frozen.py pipeline.

Standard-library only. Keeps previous files; logs every launched command.
This file does NOT itself implement or modify a KD loss.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

STUDENT = 'sentence-transformers/all-MiniLM-L6-v2'
TEACHER = 'sentence-transformers/all-mpnet-base-v2'


def load_json(path):
    with Path(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def checkpoint_name(method, steps, seed, projected=False):
    if method == 'sft':
        base = f'D07_sft{steps}' + ('_projected' if projected else '')
    else:
        base = f'W2_{method}{steps}'
    return base if seed == 42 else f'{base}_seed{seed}'


def output_file(args, stem):
    suffix = '' if args.seed == 42 else f'_seed{args.seed}'
    return Path('results') / f'{stem}{args.steps}{suffix}.json'


def as_cmd_string(cmd):
    return subprocess.list2cmdline([str(x) for x in cmd])


def execute(cmd, log_path, dry_run=False):
    print('\n' + '=' * 78)
    print('COMMAND:', as_cmd_string(cmd), flush=True)
    print('LOG:', log_path, flush=True)
    if dry_run:
        print('[DRY RUN] Không thực thi; không thay đổi kết quả.')
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    with log_path.open('w', encoding='utf-8') as log:
        log.write(f'# started: {datetime.now(timezone.utc).isoformat()}\n')
        log.write('# command: ' + as_cmd_string(cmd) + '\n\n')
        log.flush()
        p = subprocess.Popen([str(x) for x in cmd], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
                             bufsize=1, env=env)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end='', flush=True)
            log.write(line)
        code = p.wait()
        log.write(f'\n# exit_code: {code}\n')
    if code:
        raise RuntimeError(f'Chương trình con thất bại (exit={code}). Đọc log: {log_path}')


def ensure_required_files():
    needed = ['scripts/01_frozen.py', 'scripts/02_train.py', 'scripts/common.py',
              'data/scifact/corpus.jsonl', 'data/scifact/queries.jsonl',
              'data/scifact/qrels/train.tsv']
    missing = [p for p in needed if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError('Thiếu file/thư mục ở thư mục gốc dự án: ' + ', '.join(missing))


def train_help():
    p = subprocess.run([sys.executable, 'scripts/02_train.py', '--help'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    if p.returncode:
        raise RuntimeError('Không đọc được --help của 02_train.py:\n' + (p.stderr or p.stdout)[-4000:])
    necessary = ('--method', '--steps', '--batch', '--seed', '--out', '--projection-head')
    absent = [f for f in necessary if f not in p.stdout]
    if absent:
        raise RuntimeError('Phiên bản 02_train.py thiếu tùy chọn: ' + ', '.join(absent))
    return p.stdout


def gpu_check():
    p = subprocess.run([sys.executable, '-c',
                        "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(p.stdout or p.stderr)
    if p.returncode or 'CUDA: True' not in p.stdout:
        raise RuntimeError('CUDA chưa sẵn sàng. Không âm thầm fallback về CPU.')


def spec_ok(runfile, method, args, projected):
    try:
        x = load_json(runfile)
        return (x.get('method') == method and int(x.get('seed', -1)) == args.seed
                and int(x.get('steps', -1)) == args.steps
                and int(x.get('batch', -1)) == args.batch
                and abs(float(x.get('lr', -1)) - args.lr) < 1e-12
                and abs(float(x.get('kd_weight', -1)) - args.kd_weight) < 1e-12
                and abs(float(x.get('temperature', -1)) - args.temperature) < 1e-12
                and bool(x.get('projection_head', False)) == bool(projected)
                and x.get('student', STUDENT) == args.student
                and (method == 'sft' or x.get('teacher', TEACHER) == args.teacher))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def train_one(args, help_text, method, projected=False, learn=False):
    if learn:
        label = f'D07_LEARN_{method}' + ('_projected' if projected else '')
        if args.seed != 42:
            label += f'_seed{args.seed}'
        out = Path('results') / label
        nsteps = 1
        batch = 2
    else:
        out = Path('results') / checkpoint_name(method, args.steps, args.seed, projected)
        nsteps = args.steps
        batch = args.batch

    if out.exists():
        if learn:
            if (out / 'run.json').is_file() and (out / 'student' / 'modules.json').is_file():
                print('Bỏ qua demo đã có:', out)
                return
            raise RuntimeError(f'{out} là demo chưa hoàn chỉnh. Đổi tên thư mục này rồi chạy lại.')
        if (out / 'student' / 'modules.json').exists() and (out / 'run.json').exists() and spec_ok(out / 'run.json', method, args, projected):
            print('Bỏ qua checkpoint hoàn chỉnh và cùng cấu hình:', out)
            return
        raise RuntimeError(f'{out} đã tồn tại nhưng khác cấu hình hoặc chưa hoàn chỉnh. Hãy di chuyển/đổi tên thư mục đó trước khi chạy lại.')

    cmd = [sys.executable, 'scripts/02_train.py', '--method', method,
           '--student', args.student, '--teacher', args.teacher,
           '--steps', str(nsteps), '--batch', str(batch),
           '--seed', str(args.seed), '--lr', str(args.lr),
           '--kd_weight', str(args.kd_weight), '--temperature', str(args.temperature),
           '--out', str(out)]
    if projected:
        cmd.append('--projection-head')
    if learn and '--explain' in help_text:
        cmd.append('--explain')
        if '--explain-steps' in help_text:
            cmd += ['--explain-steps', '1']
    if learn and '--explain' not in help_text:
        print('LƯU Ý: 02_train.py hiện tại không hỗ trợ --explain; chỉ in loss có sẵn.')

    execute(cmd, Path('results/logs') / ('TRAIN_' + out.name + '.txt'), args.dry_run)
    if not args.dry_run:
        if not (out / 'run.json').exists() or not (out / 'student' / 'modules.json').exists():
            raise RuntimeError(f'02_train.py kết thúc nhưng thiếu checkpoint/metadata ở {out}')


def eval_one(args, models, outfile):
    if not models:
        raise RuntimeError('Chưa có checkpoint nào để đánh giá.')
    for model in models:
        if not args.dry_run and not (Path(model) / 'modules.json').is_file():
            raise FileNotFoundError('Checkpoint chưa sẵn sàng: ' + str(model))
    if outfile.exists():
        x = load_json(outfile)
        if (isinstance(x, list) and len(x) == len(models)
                and [str(y.get('model')) for y in x] == [str(m) for m in models]
                and all(y.get('n_queries') == 169 and y.get('split') == 'train' and y.get('subset') == 'dev' for y in x)):
            print('Bỏ qua đánh giá đã xong, đủ 169 queries:', outfile)
            return
        raise RuntimeError(f'{outfile} tồn tại nhưng kết quả/cấu hình không khớp. Đổi tên hoặc lưu bản cũ trước khi chạy lại.')
    cmd = [sys.executable, 'scripts/01_frozen.py', '--split', 'train', '--subset', 'dev',
           '--limit-queries', '0', '--device', 'cuda', '--batch', str(args.eval_batch),
           '--no-cache', '--models', *[str(m) for m in models], '--out', str(outfile)]
    execute(cmd, Path('results/logs') / ('EVAL_' + outfile.stem + '.txt'), args.dry_run)
    if not args.dry_run:
        x = load_json(outfile)
        if len(x) != len(models) or any(r.get('n_queries') != 169 for r in x):
            raise RuntimeError('Kết quả đánh giá thiếu model hoặc không đủ 169 queries. Không đưa vào báo cáo.')


def make_report(args):
    paths = [output_file(args, 'D07_sft'), output_file(args, 'W2_kd')]
    paths = [p for p in paths if p.is_file()]
    if args.dry_run and not paths:
        paths = [output_file(args, 'D07_sft'), output_file(args, 'W2_kd')]
    if not paths and not args.dry_run:
        raise RuntimeError('Chưa có JSON evaluation cho SFT hoặc KD. Chạy --phase eval trước.')
    cmd = [sys.executable, 'scripts/13_compare_sft_kd.py',
           '--frozen', args.frozen, '--bm25', args.bm25,
           '--errors', args.errors, '--evaluations', *[str(p) for p in paths],
           '--out', str(Path('results') / f'GR2_SFT_KD_SO_SANH_{args.steps}steps_seed{args.seed}')]
    execute(cmd, Path('results/logs') / f'GR2_compare_seed{args.seed}.txt', args.dry_run)


def teacher_screen(args):
    out = Path('results') / 'D06_teacher_screen_dev.json'
    if out.exists():
        raise RuntimeError(f'{out} đã tồn tại; giữ file cũ và chọn tên khác nếu muốn chạy lại.')
    cmd = [sys.executable, 'scripts/01_frozen.py', '--split', 'train', '--subset', 'dev',
           '--limit-queries', '0', '--device', 'cuda', '--batch', str(args.eval_batch),
           '--models', args.candidate_teacher, args.student, '--out', str(out)]
    execute(cmd, Path('results/logs/D06_teacher_screen_dev.txt'), args.dry_run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('check', 'learn', 'sft', 'kd', 'eval', 'report', 'all', 'teacher-screen'), default='check')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--eval-batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--kd-weight', type=float, default=.5)
    p.add_argument('--temperature', type=float, default=.1)
    p.add_argument('--student', default=STUDENT)
    p.add_argument('--teacher', default=TEACHER)
    p.add_argument('--candidate-teacher', default='BAAI/bge-large-en-v1.5')
    p.add_argument('--frozen', default='results/D03_frozen_full_dev.json')
    p.add_argument('--bm25', default='results/D04_bm25_full_dev.json')
    p.add_argument('--errors', default='results/D03_frozen_full_dev_error_cases.json')
    p.add_argument('--dry-run', action='store_true', help='Print commands without training/downloading')
    args = p.parse_args()

    if args.steps < 1 or args.batch < 2 or args.eval_batch < 1 or args.lr <= 0:
        p.error('Yêu cầu --steps>=1, --batch>=2, --eval-batch>=1, --lr>0')
    ensure_required_files()
    help_text = train_help()
    if not args.dry_run:
        gpu_check()
    if args.phase == 'check':
        print('CHECK OK: đúng thư mục dự án, dataset và training CLI có sẵn.')
        print('Mô hình teacher hiện dùng:', args.teacher)
        print('Lệnh xem trước: python scripts/12_run_experiments.py --phase sft --dry-run')
        return
    if args.phase == 'teacher-screen':
        teacher_screen(args)
        return
    if args.phase == 'learn':
        for method in ('sft', 'score_kd', 'relation_kd', 'output_mse'):
            train_one(args, help_text, method, learn=True)
        return
    if args.phase in ('sft', 'all'):
        train_one(args, help_text, 'sft')
        train_one(args, help_text, 'sft', projected=True)
    if args.phase in ('kd', 'all'):
        for method in ('score_kd', 'relation_kd', 'output_mse'):
            train_one(args, help_text, method)
    if args.phase in ('eval', 'all'):
        sft = [Path('results') / checkpoint_name('sft', args.steps, args.seed, k) / 'student' for k in (False, True)]
        kd = [Path('results') / checkpoint_name(k, args.steps, args.seed) / 'student'
              for k in ('score_kd', 'relation_kd', 'output_mse')]
        for models, out in ((sft, output_file(args, 'D07_sft')), (kd, output_file(args, 'W2_kd'))):
            if args.dry_run or all((m / 'modules.json').is_file() for m in models):
                eval_one(args, models, out)
            else:
                print('Bỏ qua nhóm eval vì thiếu checkpoint:', ', '.join(str(x) for x in models if not (x / 'modules.json').is_file()))
        if args.phase == 'eval' and not args.dry_run and not (output_file(args, 'D07_sft').exists() or output_file(args, 'W2_kd').exists()):
            raise RuntimeError('Không có checkpoint hợp lệ nào để đánh giá.')
    if args.phase in ('report', 'all'):
        make_report(args)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, FileNotFoundError, OSError, ValueError) as e:
        print('\nLỖI:', e, file=sys.stderr)
        sys.exit(1)
