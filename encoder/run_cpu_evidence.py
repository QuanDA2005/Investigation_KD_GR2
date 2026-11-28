"""Bounded, real-model CPU feasibility run. Main scientific run remains the clean GPU study."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'cpu_screen_data'
CACHE=ROOT/'cpu_screen_cache'
STUDY=ROOT/'studies/cpu_public_checkpoint_pilot_v1'


def run(arguments):
    command=[sys.executable,str(ROOT/'experiment.py')]+[str(v) for v in arguments]
    with (STUDY/'commands.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(command)+'\n')
    print('START',arguments[0],str(arguments[-1]),flush=True)
    with (STUDY/'console.log').open('a',encoding='utf-8') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('CPU step failed. See console.log; no score substituted.')


def main():
    STUDY.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(line) for line in (DATA/'fit.jsonl').read_text(encoding='utf-8').splitlines()]
    source=ROOT/'cpu_pilot_cache/full_fit.npz';target=CACHE/'full_fit.npz'
    if not target.exists():
        with np.load(source) as z:
            lookup={v:i for i,v in enumerate(z['ids'].tolist())};idx=[lookup[r['id']] for r in rows]
            logits=z['logits'][idx];lengths=z['lengths'][idx]
            np.savez_compressed(target,logits=logits,lengths=lengths,ids=np.array([r['id'] for r in rows]))
        meta=json.loads(source.with_suffix('.json').read_text())
        meta.update(data_dir=str(DATA),ids_sha256=hashlib.sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest(),
            accuracy=float((logits.argmax(-1)==np.array([r['label'] for r in rows])).mean()),
            derived_from=str(source),elapsed_scope='Original forward elapsed covers2048; this cache is identity-checked512-row subset, no new forward timing.')
        target.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    common=['--device','cpu','--data-dir',DATA,'--cache-dir',CACHE,'--max-length','128','--threads','4']
    if not (CACHE/'d8_fit.json').exists():run(['cache',*common,'--name','d8','--depth','8','--rule','even','--batch','8'])
    if not (CACHE/'teacher_fit.json').exists():run(['cache',*common,'--name','teacher','--model',ROOT/'models/roberta-large-mnli','--batch','4'])
    if not (STUDY/'screen').exists():run(['screen',*common,'--names','d8','--select-size','128','--output',STUDY/'screen'])
    matrix=[(selector,objective) for selector in ['random','js','damage'] for objective in ['ce','kd']]
    lock=dict(seed=42,depth=8,rule='even',steps=40,batch=4,accum=1,max_length=128,select_size=128,matrix=matrix,
        interpretation='CPU feasibility/public-checkpoint pilot, NOT clean heldout scientific evidence')
    lock_path=STUDY/'LOCKED_MATRIX.json'
    if lock_path.exists() and json.loads(lock_path.read_text())!=json.loads(json.dumps(lock)):raise ValueError('CPU matrix changed')
    lock_path.write_text(json.dumps(lock,indent=2),encoding='utf-8')
    for selector,objective in matrix:
        out=STUDY/f'{selector}_{objective}'
        if (out/'result.json').exists():continue
        options=['train',*common,'--depth','8','--rule','even','--initial-cache','d8','--seed','42','--steps','40',
            '--batch','4','--accum','1','--select-size','128','--selection',selector,'--objective',objective,
            '--checkpoint-every','20','--save-model','--output',out]
        if (out/'resume.pt').exists():options+=['--resume']
        run(options)
    for name,depth in [('full',0),('pruned_init',8)]:
        out=STUDY/(name+'_eval_dev')
        if not (out/'metrics.json').exists():run(['evaluate',*common,'--split','dev','--depth',depth,'--rule','even','--batch','8','--output',out])
    for selector,objective in matrix:
        out=STUDY/f'{selector}_{objective}'
        if not (out/'eval_dev/metrics.json').exists():run(['evaluate',*common,'--split','dev','--model',out/'model','--batch','8','--output',out/'eval_dev'])
    subprocess.run([sys.executable,str(ROOT/'summarize.py'),'--study',str(STUDY)],check=True)
    print('CPU feasibility pilot finished. Read upstream exposure caveat before interpreting dev values.',flush=True)


if __name__=='__main__':main()
