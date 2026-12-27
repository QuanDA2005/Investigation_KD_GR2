from GR2_EXPORT import *
import tempfile

def put(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x))
def pred(p,rows):
    data=b''.join(json.dumps(r).encode()+b'\n' for r in rows)
    put(p/'metrics.json',dict(n=len(rows),accuracy=sum(r['label']==r['prediction'] for r in rows)/len(rows),split='selector_val',predictions_sha256=hashlib.sha256(data).hexdigest()))
    (p/'predictions.jsonl').write_bytes(data)
with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
    root=Path(tmp)
    for name,seeds in PANELS.items():
        d=root/'runs'/name
        ref=[dict(id=i,label=i%3,prediction=i%3,premise_group=str(i//2),tokens=10,genre='x') for i in range(12)]
        pred(d/'reference',ref)
        assert len(panel(d,seeds)['missing'])==9
        for mask,keep in MASKS.items():
            for seed in seeds:
                p=d/f'{mask}_full_ce_s{seed}'
                put(p/'contract.json',dict(keep=keep,scope='full',objective='ce',seed=seed,budgets=[100,1000],reference_sha=hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest()))
                put(p/'complete.json',dict(step=1000))
                (p/'resume.pt').write_bytes(b'test')
                for step in (0,100,1000):
                    rows=[dict(r,prediction=(r['label']+int(mask=='even'))%3) for r in ref[::-1]]
                    pred(p/f'step_{step}',rows)
    export(root)
    with zipfile.ZipFile(next(root.glob('*.zip'))) as z:
        assert not any(x.endswith('.pt') for x in z.namelist())
        for name in PANELS:
            r=json.loads(z.read('CONTROL_SUMMARY.json'))[name]['step1000']
            assert r['suffix_minus_even']['premise_bootstrap95_pp']==[100,100]
            assert r['suffix_minus_full12']['delta_pp']==0
    (p/'step_1000'/'predictions.jsonl').write_bytes(b'broken')
    try:panel(d,seeds)
    except ValueError as e:assert 'digest' in str(e)
    else:raise AssertionError('Corruption accepted')
print('Synthetic export tests passed')
