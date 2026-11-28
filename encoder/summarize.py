"""Aggregate real run files; no default or fabricated scores for missing experiments."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def paired_group_bootstrap(first,second,seed=42):
    if {r['id'] for r in first}!={r['id'] for r in second}:raise ValueError('Unequal evaluation examples')
    lookup={r['id']:r for r in second};sums={};counts={}
    for r in first:
        other=lookup[r['id']]
        if r['label']!=other['label']:raise ValueError('Unequal labels')
        key=r['premise_group'];sums[key]=sums.get(key,0)+int(r['correct'])-int(other['correct']);counts[key]=counts.get(key,0)+1
    keys=sorted(sums);total=np.array([sums[k] for k in keys]);weight=np.array([counts[k] for k in keys])
    rng=np.random.default_rng(seed);values=[]
    for _ in range(2000):
        idx=rng.integers(0,len(keys),len(keys));values.append(total[idx].sum()/weight[idx].sum())
    return dict(delta=float(total.sum()/weight.sum()),ci95=np.percentile(values,[2.5,97.5]).tolist(),premise_groups=len(keys),
        interpretation='Within this seed/checkpoint, resampling evaluation premise groups; not cross-seed uncertainty.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,required=True);args=parser.parse_args()
    if not args.study.resolve().is_relative_to(ROOT):raise ValueError('Study outside experiment root')
    records=[];comparisons=[];baselines=[];recovery=[]
    for file in sorted(args.study.rglob('metrics.json')):
        if file.parent.name!='eval_dev' and file.parent.name.endswith('eval_dev'):
            baselines.append(dict(name=file.parent.name,**json.loads(file.read_text(encoding='utf-8'))))
    for path in sorted(args.study.rglob('run.json')):
        run=json.loads(path.read_text(encoding='utf-8'));folder=path.parent
        result_path=folder/'result.json';metrics_path=folder/'eval_dev/metrics.json'
        result=json.loads(result_path.read_text()) if result_path.exists() else {}
        metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        records.append(dict(run=folder.relative_to(args.study).as_posix(),status='completed' if result else 'incomplete',
            seed=run['arguments']['seed'],selection='all' if run['arguments']['select_size']==0 else run['arguments']['selection'],
            initial_cache=run['arguments']['initial_cache'],objective=run['arguments']['objective'],
            depth=len(run['retained_layers']),rule=run['arguments']['rule'],parameters=run['parameters'],
            training_seconds=result.get('training_seconds_total',result.get('training_seconds_this_invocation')),
            steps=result.get('completed_steps'),dev_accuracy=metrics.get('accuracy'),p50_ms=metrics.get('batch1_tokenize_forward_p50_ms'),
            peak_cuda=result.get('peak_cuda_allocated_bytes'),gradient_norm=result.get('encoder_probe_gradient_norm'),
            weight_delta=result.get('encoder_probe_weight_delta_l2')))
        base=args.study/'full_eval_dev/predictions.jsonl'
        if not base.exists():base=args.study/f"baseline_{run['arguments']['rule']}_d0_eval_dev/predictions.jsonl"
        initial=args.study/'pruned_init_eval_dev/predictions.jsonl'
        if not initial.exists():initial=args.study/f"baseline_{run['arguments']['rule']}_{run['arguments']['initial_cache']}_eval_dev/predictions.jsonl"
        after=folder/'eval_dev/predictions.jsonl'
        if all(f.exists() for f in [base,initial,after]):
            def read_predictions(f):return {r['id']:r for r in [json.loads(line) for line in f.read_text().splitlines()]}
            b=read_predictions(base);before=read_predictions(initial);now=read_predictions(after)
            if not set(b)==set(before)==set(now):raise ValueError('Unequal baseline evaluation IDs')
            damaged=[key for key in b if b[key]['correct'] and not before[key]['correct']]
            stable=[key for key in b if b[key]['correct'] and before[key]['correct']]
            recovery.append(dict(run=records[-1]['run'],initially_damaged=len(damaged),repaired=sum(now[k]['correct'] for k in damaged),
                originally_correct_survivors=len(stable),new_losses_of_survivors=sum(not now[k]['correct'] for k in stable)))
    for a in records:
        if a['selection']!='damage':continue
        for b in records:
            if b['selection'] not in ['random','hard','dmu','js','unsigned']:continue
            if (a['seed'],a['objective'],a['depth'],a['rule'],a['initial_cache'])!=(b['seed'],b['objective'],b['depth'],b['rule'],b['initial_cache']):continue
            # Compare only same original retained-layer list and data contract.
            af=args.study/a['run'];bf=args.study/b['run']
            ar=json.loads((af/'run.json').read_text());br=json.loads((bf/'run.json').read_text())
            settings=['model','steps','batch','accum','lr','temperature','alpha','max_length','allow_wrong_teacher']
            if any(ar['arguments'][key]!=br['arguments'][key] for key in settings):continue
            if ar['retained_layers']!=br['retained_layers'] or ar['contract']['ids_sha256']!=br['contract']['ids_sha256']:continue
            ap=af/'eval_dev/predictions.jsonl';bp=bf/'eval_dev/predictions.jsonl'
            if not ap.exists() or not bp.exists():continue
            result=paired_group_bootstrap([json.loads(l) for l in ap.read_text().splitlines()],
                                         [json.loads(l) for l in bp.read_text().splitlines()])
            comparisons.append(dict(damage_run=a['run'],control_run=b['run'],**result))
    aggregated=[]
    groups={}
    for rec in records:
        if rec['dev_accuracy'] is not None:groups.setdefault((rec['selection'],rec['objective'],rec['depth'],rec['rule'],rec['initial_cache']),[]).append(rec)
    for key,group in groups.items():
        values=[r['dev_accuracy'] for r in group]
        # Do not collapse multiple layer rules into fake extra seeds.
        unique_seeds={r['seed'] for r in group}
        ci=None
        if len(group)==len(unique_seeds)==3:
            half=4.30265272975*np.std(values,ddof=1)/math.sqrt(3);mean=float(np.mean(values));ci=[mean-half,mean+half]
        aggregated.append(dict(selection=key[0],objective=key[1],depth=key[2],rule=key[3],initial_cache=key[4],runs=len(group),unique_seeds=len(unique_seeds),
            mean_accuracy=float(np.mean(values)),three_seed_t_ci95=ci))
    output=dict(records=records,baselines=baselines,recovery=recovery,comparisons=comparisons,groups=aggregated,missing_metrics_are_null=True,
        official_test=False,negative_results_policy='CI crossing zero or no stable advantage is inconclusive/negative, not method success.')
    (args.study/'SUMMARY.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    lines=['# Kết quả thực nghiệm thực sự có trên đĩa','',
        'Bảng chỉ đọc run/result/eval artifacts. Ô trống là chưa chạy/chưa hoàn tất. Không suy novelty từ smoke hoặc một seed. Train seconds là cumulative retained checkpoint lineage nếu có; failed/replayed work trong abandoned_attempt files phải cộng riêng khi báo tổng cost.','',
        '| Run | Steps | Params | Train seconds | Dev accuracy | Batch1 p50 ms |','|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| '+' | '.join(str(r[k]) if r[k] is not None else 'unrun' for k in ['run','steps','parameters','training_seconds','dev_accuracy','p50_ms'])+' |')
    lines+=['','Paired comparisons và uncertainty xem SUMMARY.json. Không có official test. Data/checkpoint provenance phải đọc trong run.json và data MANIFEST trước khi dùng số.','']
    (args.study/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(runs=len(records),completed=sum(r['status']=='completed' for r in records),comparisons=len(comparisons))))


if __name__=='__main__':main()
