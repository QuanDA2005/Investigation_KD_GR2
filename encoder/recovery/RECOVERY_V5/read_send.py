"""Read the V5 export without executing archived code or unpickling anything. Standard library."""
import zipfile,sys,json,math,random,statistics as st,hashlib,itertools
from pathlib import Path
HOME=Path(__file__).resolve().parent
names=sorted('suffix even swap7 swap9 late middle prefix spread'.split())
def require(test,msg):
    if not test: raise ValueError(msg)
def pair(a,b):
    if a==b:return '0.00 [0.00, 0.00]'
    # Same premise indexes for all seeds, uniform paired resampling of premises.
    per=[st.mean(x)-st.mean(y) for x,y in zip(zip(*a),zip(*b))]
    rng=random.Random(5122026)
    means=sorted(100*sum(rng.choices(per,k=len(per)))/len(per) for _ in range(2000))
    return f'{100*st.mean(per):+.2f} [{means[49]:+.2f}, {means[1949]:+.2f}]'
def render(read):
    p=read('protocol.json')
    require(p['signature']=='c716b1d4fd561a3784d46239da136dd535dbe53d1ec82cc7cdc0c1cfb6cdefaa' and len(set(p['group_hash']))==len(p['group_hash'])==3000 and p['official_test']==False,'Reserve protocol')
    seeds=read('progress.json')['complete_seeds']
    require(seeds in [[],[2042],[2042,4042]],'Unexpected seed log')
    pick=read('selection.json')
    stats={n:read('stats/'+n+'_42.json') for n in names}
    for k in ['acc0','nll0','acc100','nll100','ridge']:
        val={n:read('probe/'+n+'.json')['accuracy'] if k=='ridge' else stats[n][k]*(-1 if k.startswith('nll') else 1) for n in names}
        require(val==pick['rules'][k] and max(names,key=val.get)==pick['choices'][k],'Ranking mismatch '+k)
    r=['# Recovery after layer pruning','',f'Completed evaluation seeds: {seeds}. Internal MNLI only.','',
       '| Cut | Initial % | Ridge % | Step 100 % | Step 1000 % |','|---|---:|---:|---:|---:|']
    for n in names:
        d=stats[n]
        r.append(f"| {n} | {100*d['acc0']:.2f} | {100*pick['rules']['ridge'][n]:.2f} | {100*d['acc100']:.2f} | {100*d['acc1000']:.2f} |")
    r+=['','Screening only, seed 42, 2,000 selector pairs. Step 1000 is retrospective.','',
        'Initial rule chose '+pick['choices']['acc0']+'. Short training chose '+pick['choices']['acc100']+'. Ridge chose '+pick['choices']['ridge']+'.']
    if not seeds:return r+['','No independent evaluation completed.']
    corr={n:[] for n in names}
    for n,s in itertools.product(names,seeds):
        d=read(f'held/{n}_{s}.json')
        require(d['mask']==n and d['seed']==s and len(d['correct'])==3000 and set(d['correct'])<={0,1} and math.isclose(st.mean(d['correct']),d['accuracy']),'Bad held data')
        corr[n].append(d['correct'])
    acc={n:100*st.mean(map(st.mean,v)) for n,v in corr.items()}
    peak=max(acc.values())
    r+=['','## Fresh internal evaluation','',
        '3,000 premise groups. Scores after 1,000 CE updates. One seed is preliminary.','',
        '| Cut | '+' | '.join(map(str,seeds))+' | Mean % |','|---|'+'---:|'*(1+len(seeds))]
    for n in names:r.append('| '+n+' | '+' | '.join(f'{100*st.mean(x):.2f}' for x in corr[n])+f' | {acc[n]:.2f} |')
    r+=['','| Rule | Selected cut | Accuracy % | Gap to observed best, pp |','|---|---|---:|---:|']
    for k,n in pick['choices'].items():
        require(k not in ['suffix','even'] or k==n,'Fixed cut changed')
        r.append(f'| {k} | {n} | {acc[n]:.2f} | {peak-acc[n]:.2f} |')
    u=st.mean(acc.values())
    r+= [f'| Uniform expectation | All | {u:.2f} | {peak-u:.2f} |','','## Paired differences in percentage points','']
    for a,b in [('acc100','acc0'),('acc100','suffix'),('acc100','ridge'),('swap7','even'),('swap9','even')]:
        x,y=[pick['choices'].get(k,k) for k in (a,b)]
        r.append(f'- {a} minus {b} ({x} vs {y}) = '+pair(corr[x],corr[y])+('. Same cut.' if x==y else '.'))
    r+=['','Intervals use 2,000 paired bootstrap samples of premises with seeds fixed. They exclude training and search uncertainty. Only the first comparison is primary. The best observed cut is an optimistic reference. The two swaps also change the layer removed in place of layer 8.']
    return r
def analyze(path):
    with zipfile.ZipFile(path) as z:
        require(len(z.namelist())==len(set(z.namelist())) and z.testzip() is None,'Duplicate or corrupt files')
        def read(key):return json.loads(z.read(key))
        for f in ['study.py','reserve.py']:
            require(hashlib.sha256(z.read(f)).hexdigest()==read('protocol.json')['hashes'][f]==hashlib.sha256((HOME/f).read_bytes()).hexdigest(),'Code mismatch '+f)
        lines=render(read)
    out=path.with_suffix('.md')
    with out.open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    print(out)
if __name__=='__main__':analyze(Path(sys.argv[1]))

