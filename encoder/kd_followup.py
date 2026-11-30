"""Run ordinary logit KD against completed CE runs with matched data and training budgets."""
import argparse
import json
import subprocess
import sys

from artifact_contract import file_digest
from teacher_audit import ROOT, compare_files, inside, read_json


VALUE_FLAGS = ('data_dir', 'cache_dir', 'model', 'device', 'threads', 'batch', 'max_length',
               'depth', 'rule', 'select_size', 'selection', 'initial_cache', 'seed', 'steps',
               'accum', 'lr', 'temperature', 'alpha', 'checkpoint_every')
BOOL_FLAGS = ('allow_wrong_teacher', 'amp', 'checkpointing')


def check_ce(ce):
    run = read_json(ce / 'run.json')
    args = run['arguments']
    contract = run['contract']
    if args['objective'] != 'ce' or args['fresh_head'] or args['continuation_reference'] or args['select_size'] <= 0:
        raise ValueError('Use a completed, fixed-subset recovery CE arm without a fresh head')
    if read_json(ce / 'result.json')['completed_steps'] != args['steps']:
        raise ValueError('CE steps differ from the original training budget')
    if not (ce / 'model/config.json').is_file():
        raise FileNotFoundError('The matching CE model was not saved')
    for key in ('data_dir', 'cache_dir', 'model'):
        inside(args[key])
    requested = read_json(ce.parent / 'REQUESTED_STUDY.json')
    for name in ('experiment.py', 'research_core.py', 'artifact_contract.py'):
        if requested['code_sha256'][name] != file_digest(ROOT / name):
            raise ValueError(f'CE was trained with a different implementation of {name}')
    if not contract.get('cache_sha256') or not contract.get('rows_sha256'):
        raise ValueError('CE is missing the sealed fit/cache contract')
    return args, contract, read_json(ce / 'selected_ids.json')


def verify_match(ce_args, ce_contract, ce_ids, kd):
    run = read_json(kd / 'run.json')
    args = run['arguments']
    matching_keys = set(ce_args) - {'objective', 'output', 'resume'}
    if args['objective'] != 'kd' or any(args[key] != ce_args[key] for key in matching_keys):
        raise ValueError('KD and CE run settings differ')
    expected = dict(ce_contract, settings=dict(ce_contract['settings'], objective='kd'))
    if run['contract'] != expected or read_json(kd / 'selected_ids.json') != ce_ids:
        raise ValueError('KD and CE fit rows, source/cache hashes, or selected ID order differ')


def execute(options):
    subprocess.run([sys.executable, str(ROOT / 'experiment.py'), *map(str, options)], cwd=ROOT, check=True)


def eval_predictions(model, output, args, split):
    predictions = output / 'predictions.jsonl'
    metrics = output / 'metrics.json'
    if not predictions.exists() or not metrics.exists():
        execute(['evaluate', '--split', split, '--model', model, '--output', output,
                 '--data-dir', args['data_dir'], '--device', args['device'], '--threads', args['threads'],
                 '--batch', args['batch'], '--max-length', args['max_length']])
    if read_json(metrics)['split'] != split:
        raise ValueError('Stored evaluation split disagrees with comparison split')
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ce-run', required=True, nargs='+', help='One or more completed CE arm directories')
    parser.add_argument('--out', required=True, help='New output directory inside this experiment')
    parser.add_argument('--split', choices=('selector_val', 'dev'), default='selector_val')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    out = inside(args.out)
    references = [inside(value) for value in args.ce_run]
    if len({ref.name for ref in references}) != len(references):
        raise ValueError('CE arm folder names must be unique within a follow-up')
    if any(ref.is_relative_to(out) or out.is_relative_to(ref.parent) for ref in references):
        raise ValueError('Use a separate follow-up directory outside the original study')
    reviewed = [(ref, *check_ce(ref)) for ref in references]
    request = dict(split=args.split, ce_runs=[str(ref) for ref in references],
                   ce_run_sha256=[file_digest(ref / 'run.json') for ref in references])
    print(json.dumps(request, indent=2), flush=True)
    if args.check_only:
        return
    from artifact_contract import atomic_json

    output_contract = out / 'FOLLOWUP_LOCK.json'
    if output_contract.exists():
        if read_json(output_contract) != request:
            raise ValueError('Existing follow-up differs; use a new output directory')
    else:
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(output_contract, request)
    report = {}
    for ref, config, contract, ids in reviewed:
        target = inside(out / ref.name / 'kd')
        if not (target / 'result.json').exists():
            options = ['train', '--objective', 'kd', '--output', target, '--save-model']
            for name in VALUE_FLAGS:
                options.extend(['--' + name.replace('_', '-'), config[name]])
            for name in BOOL_FLAGS:
                if config[name]:
                    options.append('--' + name.replace('_', '-'))
            if (target / 'resume.pt').exists():
                options.append('--resume')
            execute(options)
        verify_match(config, contract, ids, target)
        if read_json(target / 'result.json')['completed_steps'] != config['steps']:
            raise ValueError('KD did not complete the matched optimizer budget')
    for ref, config, _, ids in reviewed:
        target = inside(out / ref.name / 'kd')
        evaluation = inside(out / ref.name)
        ce_predictions = eval_predictions(ref / 'model', evaluation / 'ce_eval', config, args.split)
        kd_predictions = eval_predictions(target / 'model', evaluation / 'kd_eval', config, args.split)
        report[ref.name] = dict(seed=config['seed'], selection=config['selection'], selected_examples=len(ids),
                               optimizer_steps=config['steps'], **compare_files(ce_predictions, kd_predictions))
    result_file = out / 'RESULTS.json'
    result = dict(split=args.split, arms=report)
    if result_file.exists():
        if read_json(result_file) != result:
            raise ValueError('Existing comparison differs; use a new output directory')
    else:
        atomic_json(result_file, result)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
