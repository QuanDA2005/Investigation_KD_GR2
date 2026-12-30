"""Validate a supplied Quick / Final export and calculate paired intervals from hard predictions."""
from pathlib import Path
import csv,io,json,sys,math,zipfile,random,hashlib
from collections import Counter
here=Path(__file__).resolve().parent
v=here.parent
sys.path.insert(0,str(v/'RECOVERY_V11'))
import design as d
def interval(vectors):
    # One fixed group of models. Sample premises, retaining all seeds together.
    n=len(vectors[0])
    values=[sum(r)/len(r) for r in zip(*vectors)]
    rng=random.Random(4011)
    groups=Counter(values);cum=[];n0=0
    for i in sorted(groups):
        n0+=groups[i];cum.append(n0)
    B=sorted(100*sum(rng.choices(sorted(groups),cum_weights=cum,k=n))/n for _ in range(5000))
    return [round(x,4) for x in [100*sum(values)/n,B[124],B[4874]]]
def test(path):
    rows=d.fresh(v.parent/'encoder/data/mnli_train_0.parquet')
    base=json.loads((v/'RECOVERY_V11/inputs.json').read_bytes())
    assert d.digest(rows)==base['slice_sha'] and len(set(x['id'] for x in rows))==3000
    assert path.parent==here and path.name.startswith(('FINAL_SEND_','V11_QUICK_SEND_'))
    archive=zipfile.ZipFile(path)
    assert len(set(archive.namelist()))==len(archive.namelist()) and sum(i.file_size for i in archive.infolist())<32000000 and archive.testzip() is None
    out={'archive_sha':d.sha(path.read_bytes()),'seeds':{},'contrasts':{}}
    deltas={};nseed=0
    for root in [n[:-9] for n in archive.namelist() if n.endswith('plan.json')]:
        get=lambda name:archive.read(root+name)
        J=lambda name:json.loads(get(name))
        C=lambda name:list(csv.DictReader(io.StringIO(get(name).decode())))
        plan=J('plan.json')
        s=plan['seed'];nseed+=1
        assert s in d.SEEDS and s not in out['seeds'] and plan['official_test'] is False and plan['updates']==250 and plan['endpoint']==1250 and plan['fit']==base['plan']['source']['fit'] and plan['slice_sha']==d.digest(rows)
        arms=['kd_more','repair_guard']+(['pair','mean_pair'] if root else [])
        assert plan['arms']==arms
        for name in ['design.py','run.py','objective.py','inputs.json','PROTOCOL_VI.md','analyze.py','QUICK_V11.py']+(['FINAL_PAIR.py'] if root else []):
            code=archive.read('code/'+name)
            assert d.sha(code)==plan['code'][name] and code==((here if name in ['QUICK_V11.py','FINAL_PAIR.py'] else v/'RECOVERY_V11')/name).read_bytes()
        S={x['arm']:x for x in C('summary.csv')}
        trace=None
        for arm in arms:
            hist=J(arm+'/history.json');done=J(arm+'/done.json')
            assert done['trace']==d.sha(get(arm+'/history.json')) and done['contract']==d.sha(json.dumps(plan,sort_keys=True).encode()) and done['params']==82120707
            assert [r['step'] for r in hist]==list(range(1001,1251)) and all(math.isfinite(r[x]) for r in hist for x in ('grad','loss','ce','kl_T2','hold','teach'))
            draw=[r['draw_sha'] for r in hist]
            assert trace is None or trace==draw
            trace=draw
        a=C('pred.csv')
        assert [(x['id'],int(x['label'])) for x in a]==[(x['id'],x['label']) for x in rows]
        y=[x['label'] for x in a]
        ok={m:[int(x[m]==x['label']) for x in a] for m in ['F','start6','start8']+arms}
        assert all(x[m] in '012' and len(x[m])==1 for m in ok for x in a)
        groups=['K' if b else ('R' if e and f else 'other') for f,e,b in zip(ok['F'],ok['start8'],ok['start6'])]
        metrics={}
        for m,pred in ok.items():
            counts=dict(fixed=sum((1-b)*x for b,x in zip(ok['start6'],pred)),broken=sum(b*(1-x) for b,x in zip(ok['start6'],pred)),
                R_saved=sum(x for g,x in zip(groups,pred) if g=='R'),lost_F=sum(b*(1-x) for b,x in zip(ok['F'],pred)),
                C_as_N=sum(x['label']=='0' and x[m]=='2' for x in a),N_as_C=sum(x['label']=='2' and x[m]=='0' for x in a))
            assert all(int(S[m][k])==n for k,n in counts.items()) and abs(float(S[m]['accuracy'])-100*sum(pred)/3000)<1e-6
            metrics[m]=dict(counts,correct=sum(pred),acc=round(sum(pred)/30,4))
        pairs={}
        for A,B in [('repair_guard','kd_more'),('kd_more','start6')]+([('pair','repair_guard'),('pair','mean_pair'),('pair','kd_more')] if root else []):
            key=A+' minus '+B
            diff=[x-b for x,b in zip(ok[A],ok[B])]
            deltas.setdefault(key,[]).append(diff)
            wins=diff.count(1);losses=diff.count(-1);n=wins+losses
            pairs[key]=dict(wins=wins,losses=losses,exact_p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n),
                pp=round(sum(diff)/30,4),by_group={g:sum(x for x,i in zip(diff,groups) if i==g) for g in ('R','K','other')})
            if not root and B=='kd_more':
                for val in (1,-1):
                    ex=[(len(x['premise'])+len(x['hypothesis']),j) for j,x in enumerate(rows) if diff[j]==val and groups[j]=='R']
                    if ex:
                        j=min(ex)[1];print(val,rows[j],a[j])
        out['seeds'][s]=dict(metrics=metrics,groups=dict(Counter(groups)),pairs=pairs,draw_sequence=d.sha(''.join(trace).encode()),fit=J('groups.json'))
        print(s,pairs)
    assert nseed>0
    for k,vals in deltas.items():out['contrasts'][k]=interval(vals)
    print(out['contrasts'])
    path.with_suffix('.audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    assert __debug__
    test(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else next(here.glob('V11_QUICK_SEND_*.zip')))
