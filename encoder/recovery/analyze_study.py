"""Read paired predictions, report selection on selector_val as exploratory."""
import argparse
import json
from pathlib import Path
import numpy as np
from study_core import prediction_report, choose_candidate


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--min-group',type=int,default=25)
    parser.add_argument('--accuracy-tolerance',type=float,default=.01)
    parser.add_argument('--require-complete-search',action='store_true')
    args=parser.parse_args()
    reference=read_rows(args.study/'reference'/'predictions.jsonl')
    results=[]
    selections=[]
    for folder in sorted(args.study.iterdir()):
        if not (folder/'contract.json').exists():continue
        contract=json.loads((folder/'contract.json').read_text())
        for pred in sorted(folder.glob('step_*/predictions.jsonl')):
            step=int(pred.parent.name.split('_')[1])
            row=prediction_report(reference,read_rows(pred),args.min_group)
            row.update(name=folder.name,step=step,seed=contract['seed'],keep=contract['keep'],
                       objective=contract['objective'],scope=contract['scope'])
            results.append(row)
    for seed in sorted({r['seed'] for r in results}):
        for step in (0,100):
            candidates=[r for r in results if r['step']==step and r['seed']==seed
                        and r['scope']=='full' and r['objective']=='ce' and len(r['keep'])==8]
            floor=results[0]['reference_accuracy']-args.accuracy_tolerance if results else 0
            for criterion in ('accuracy','retention'):
                winner=choose_candidate(candidates,floor,criterion)
                final=next((r for r in results if winner and r['name']==winner['name'] and r['step']==1000),None)
                selections.append(dict(seed=seed,selection_step=step,criterion=criterion,
                    available_candidates=len(candidates),accuracy_floor=floor,
                    winner=winner['name'] if winner else None,
                    selector_accuracy_after_1000=final['accuracy'] if final else None,
                    selector_worst_retention_after_1000=final['worst_retention'] if final else None))
    if args.require_complete_search:
        from study_core import candidate_masks
        expected={tuple(keep) for keep in candidate_masks().values()}
        for seed in [42,73,101]:
            for step in [0,100,1000]:
                found={tuple(r['keep']) for r in results if r['seed']==seed and r['step']==step
                       and r['scope']=='full' and r['objective']=='ce' and len(r['keep'])==8}
                if found!=expected:raise ValueError(f'Incomplete search panel at seed {seed}, step {step}')
    aggregated=[]
    for criterion in ['accuracy','retention']:
        for step in [0,100]:
            candidates=[]
            eligible=[r for r in results if r['step']==step and r['scope']=='full' and r['objective']=='ce' and len(r['keep'])==8]
            for keep in sorted({tuple(r['keep']) for r in eligible}):
                rows=[r for r in eligible if tuple(r['keep'])==keep]
                if len(rows)!=3:continue
                retention=[r['worst_retention'] for r in rows if r['worst_retention'] is not None]
                candidates.append(dict(name=str(list(keep)),accuracy=float(np.mean([r['accuracy'] for r in rows])),
                    worst_retention=float(np.mean(retention)) if len(retention)==3 else None))
            floor=results[0]['reference_accuracy']-args.accuracy_tolerance if results else 0
            aggregated.append(dict(criterion=criterion,step=step,candidate_count=len(candidates),
                winner=choose_candidate(candidates,floor,criterion),floor=floor,
                seed_aggregation='mean accuracy and mean per-seed worst retention over 42,73,101'))
    continuation=[]
    for row in results:
        full=args.study/f"full12_full_ce_s{row['seed']}"/f"step_{row['step']}"/'predictions.jsonl'
        student=args.study/row['name']/f"step_{row['step']}"/'predictions.jsonl'
        if len(row['keep'])==8 and full.exists():
            continuation.append(dict(name=row['name'],step=row['step'],
                comparison=prediction_report(read_rows(full),read_rows(student),args.min_group)))
    summary=dict(scope='exploratory selector_val only; no independent test claim',records=results,
                 selections=selections,aggregated_selection=aggregated,versus_full12_continuation=continuation)
    target=args.study/'ANALYSIS.json'
    target.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    for row in results:
        if row['step']==1000:
            print(row['name'], 'accuracy',round(100*row['accuracy'],3),'lost',row['lost_original_correct'],
                  'fixed',row['fixed_original_wrong'],'worst_retention',row['worst_retention'])
    print('Analysis saved to',target)


if __name__=='__main__':main()
