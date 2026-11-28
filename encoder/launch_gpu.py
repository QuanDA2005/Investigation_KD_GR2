"""Restartable staged GPU study. No official test data are downloaded/evaluated."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from artifact_contract import file_digest,rows_digest,model_digest,atomic_json

ROOT=Path(__file__).resolve().parent


def cache_complete(path):
    if not all(p.exists() for p in [path,path.with_suffix('.json'),path.with_suffix('.binding.json')]):return False
    try:
        json.loads(path.with_suffix('.json').read_text());json.loads(path.with_suffix('.binding.json').read_text())
    except (ValueError,OSError):return False
    return True


def evaluation_complete(path):
    return (path/'metrics.json').is_file() and (path/'predictions.jsonl').is_file()


def validate_warmups(study,data,args):
    if not (study/'WARMUP_SANITY.json').exists():raise ValueError('Warmup sanity gate missing; run warmup stage before cache/recover')
    sanity=json.loads((study/'WARMUP_SANITY.json').read_text())
    if set(sanity)!={'teacher','full'} or min(sanity.values())<.65:raise ValueError('Warmup sanity gate failed')
    data_rows=[json.loads(line) for line in (data/'fit.jsonl').read_text(encoding='utf-8').splitlines()]
    for role,name in [('teacher','roberta-large'),('full','roberta-base')]:
        out=study/('warmup_'+role)
        if not (out/'result.json').exists() or not (out/'model/config.json').exists():raise ValueError('Incomplete warmup model '+role)
        run=json.loads((out/'run.json').read_text());saved=run['arguments'];contract=run['contract']
        expected=dict(steps=args.warmup_steps,batch=args.batch,accum=args.accum,seed=2026,max_length=192,
            objective='ce',fresh_head=True,model=str(ROOT/'models'/name),depth=0)
        if any(saved.get(k)!=v for k,v in expected.items()):raise ValueError('Warmup settings differ from requested study: '+role)
        if contract.get('rows_sha256')!=rows_digest(data_rows) or contract.get('model_files_sha256')!=model_digest(ROOT/'models'/name):
            raise ValueError('Warmup source data/model changed: '+role)


def run(arguments,log):
    command=[sys.executable,str(ROOT/'experiment.py')]+[str(x) for x in arguments]
    print('RUN',' '.join(command),flush=True)
    with log.open('a',encoding='utf-8') as f:
        f.write('\nCOMMAND '+json.dumps(command)+'\n');f.flush()
        result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Run failed; inspect {log}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--study',default='clean_v1');p.add_argument('--stage',choices=['prepare','warmup','cache','recover','all'],default='all')
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--warmup-steps',type=int,default=3000)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,73,101]);p.add_argument('--depths',nargs='+',type=int,default=[6,8])
    p.add_argument('--rules',nargs='+',choices=['suffix','even'],default=['even'])
    p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=8)
    p.add_argument('--selectors',nargs='+',choices=['all','random','hard','dmu','js','damage','unsigned'],default=['all','random','hard','dmu','js','damage','unsigned'])
    p.add_argument('--objectives',nargs='+',choices=['ce','kd','gated','rmc'],default=['ce','kd'])
    p.add_argument('--select-size',type=int,default=4000)
    p.add_argument('--continuation-controls',action='store_true',help='Also train unpruned model on exactly the same selected IDs and schedule')
    args=p.parse_args()
    if Path(args.study).name!=args.study:raise ValueError('study must be a simple folder name')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA not available. Refusing to launch the main GPU study on CPU.')
    study=ROOT/'studies'/args.study;study.mkdir(parents=True,exist_ok=True)
    request={k:v for k,v in vars(args).items() if k!='stage'}
    request['code_sha256']={name:file_digest(ROOT/name) for name in ['experiment.py','research_core.py','artifact_contract.py','launch_gpu.py']}
    request_file=study/'REQUESTED_STUDY.json'
    if request_file.exists() and json.loads(request_file.read_text())!=request:raise ValueError('Study settings or implementation changed; use another study ID')
    if not request_file.exists():atomic_json(request_file,request)
    log=study/'launcher.log';data=study/'data';common=['--device','cuda','--max-length','192','--data-dir',data,'--threads','4']
    phases=['prepare','warmup','cache','recover'] if args.stage=='all' else [args.stage]
    if 'prepare' in phases and not (data/'MANIFEST.json').exists():
        run(['prepare','--data-dir',data,'--fit-size','40000','--selector-size','2000','--dev-size','2000'],log)
    # Raw pretrained models must be downloaded using fetch_assets.py --clean before this launcher.
    # Same task-fit data, no cached NLI checkpoint initialization for this clean study.
    if 'warmup' in phases:
        for role,name in [('teacher','roberta-large'),('full','roberta-base')]:
            out=study/('warmup_'+role)
            if (out/'result.json').exists():continue
            source=ROOT/'models'/name
            if not (source/'config.json').exists():raise FileNotFoundError(f'Run fetch_assets.py --clean first: {source}')
            options=['train',*common,'--model',source,'--output',out,'--fresh-head','--objective','ce',
                '--seed','2026','--steps',args.warmup_steps,'--batch',args.batch,'--accum',args.accum,
                '--amp','--checkpointing','--checkpoint-every','250','--save-model']
            if (out/'resume.pt').exists():options+=['--resume']
            run(options,log)
        sanity={}
        for role in ['teacher','full']:
            evaluation=study/('warmup_'+role)/'eval_selector_val'
            if not evaluation_complete(evaluation):run(['evaluate',*common,'--split','selector_val',
                '--model',study/('warmup_'+role)/'model','--batch',args.batch,'--output',evaluation],log)
            sanity[role]=json.loads((evaluation/'metrics.json').read_text())['accuracy']
        atomic_json(study/'WARMUP_SANITY.json',sanity)
        if min(sanity.values())<.65:raise RuntimeError('Task fine-tuning sanity gate<65%; inspect before running recovery. Dev not opened.')
    if any(phase in phases for phase in ['warmup','cache','recover']):validate_warmups(study,data,args)
    if 'cache' in phases:
        for rule in args.rules:
            cache=study/('cache_'+rule)
            definitions=[('teacher',study/'warmup_teacher/model',0),('full',study/'warmup_full/model',0)]
            definitions += [(f'd{depth}',study/'warmup_full/model',depth) for depth in args.depths]
            if 'rmc' in args.objectives:
                for depth in [6,8]:
                    if not any(n==f'd{depth}' for n,_,_ in definitions):definitions.append((f'd{depth}',study/'warmup_full/model',depth))
            for name,model,depth in definitions:
                if cache_complete(cache/(name+'_fit.npz')):continue
                run(['cache',*common,'--cache-dir',cache,'--model',model,'--depth',depth,'--rule',rule,
                    '--name',name,'--batch',args.batch],log)
            screen=study/('screen_'+rule)
            if not screen.exists():run(['screen',*common,'--cache-dir',cache,'--names',*[f'd{d}' for d in args.depths],
                '--select-size',args.select_size,'--output',screen],log)
    if 'recover' in phases:
        # This locks the matrix before opening dev. Each seed shares exactly the same initializer.
        matrix=[]
        for rule in args.rules:
            for depth in args.depths:
                for seed in args.seeds:
                    for selector in args.selectors:
                        for objective in args.objectives:matrix.append((rule,depth,seed,selector,objective))
        matrix_file=study/'LOCKED_MATRIX.json'
        contract=dict(matrix=matrix,steps=args.steps,warmup_steps=args.warmup_steps,batch=args.batch,accum=args.accum,
                      select_size=args.select_size,continuation_controls=args.continuation_controls)
        if matrix_file.exists() and json.loads(matrix_file.read_text())!=json.loads(json.dumps(contract)):
            raise ValueError('Matrix changed; use a new study ID')
        atomic_json(matrix_file,contract)
        for rule,depth,seed,selector,objective in matrix:
            out=study/f'{rule}_d{depth}_s{seed}_{selector}_{objective}'
            if not (out/'result.json').exists():
                options=['train',*common,'--cache-dir',study/('cache_'+rule),'--model',study/'warmup_full/model',
                    '--depth',depth,'--rule',rule,'--initial-cache',f'd{depth}','--selection','random' if selector=='all' else selector,
                    '--select-size',0 if selector=='all' else args.select_size,
                    '--objective',objective,'--seed',seed,'--steps',args.steps,'--batch',args.batch,'--accum',args.accum,
                    '--amp','--checkpointing','--checkpoint-every','250','--save-model','--output',out]
                if (out/'resume.pt').exists():options+=['--resume']
                run(options,log)
            if args.continuation_controls:
                reference=study/f'continue_from_{rule}_d{depth}_s{seed}_{selector}_{objective}'
                if not (reference/'result.json').exists():
                    options=['train',*common,'--cache-dir',study/('cache_'+rule),'--model',study/'warmup_full/model',
                        '--initial-cache',f'd{depth}','--rule',rule,'--continuation-reference','--selection','random' if selector=='all' else selector,
                        '--select-size',0 if selector=='all' else args.select_size,'--objective',objective,'--seed',seed,
                        '--steps',args.steps,'--batch',args.batch,'--accum',args.accum,'--amp','--checkpointing',
                        '--checkpoint-every','250','--save-model','--output',reference]
                    if (reference/'resume.pt').exists():options+=['--resume']
                    run(options,log)
                if json.loads((out/'selected_ids.json').read_text())!=json.loads((reference/'selected_ids.json').read_text()):
                    raise ValueError('Continuation control selected different data')
        # Evaluate only after the full planned recovery matrix has trained.
        for rule in args.rules:
            for depth in [0,*args.depths]:
                target=study/f'baseline_{rule}_d{depth}_eval_dev'
                if not evaluation_complete(target):run(['evaluate',*common,'--split','dev','--model',study/'warmup_full/model',
                    '--depth',depth,'--rule',rule,'--batch',args.batch,'--output',target],log)
        if not evaluation_complete(study/'teacher_eval_dev'):run(['evaluate',*common,'--split','dev','--model',study/'warmup_teacher/model',
            '--batch',args.batch,'--output',study/'teacher_eval_dev'],log)
        for rule,depth,seed,selector,objective in matrix:
            out=study/f'{rule}_d{depth}_s{seed}_{selector}_{objective}'
            if not evaluation_complete(out/'eval_dev'):run(['evaluate',*common,'--split','dev','--model',out/'model',
                '--batch',args.batch,'--output',out/'eval_dev'],log)
            if args.continuation_controls:
                reference=study/f'continue_from_{rule}_d{depth}_s{seed}_{selector}_{objective}'
                if not evaluation_complete(reference/'eval_dev'):run(['evaluate',*common,'--split','dev','--model',reference/'model',
                    '--batch',args.batch,'--output',reference/'eval_dev'],log)
    print('Stage complete. Inspect launcher.log and individual run manifests; no test evaluation.',flush=True)


if __name__=='__main__':main()
