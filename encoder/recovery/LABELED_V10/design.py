"""V10: deterministic labeled NLI grids. No downloaded or model-written labels."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
NAMES="Ada Ben Cara Dan Emma Finn Gina Hugo Iris Jack Kate Leo Maya Noah Olga Paul Rosa Sam Tina Ugo Vera Will Yara Zane Alex Bob Chloe Diego Ella Felix Grace Henry".split()
def pairs():
    for k in range(8):
        a,b=NAMES[2*k:2*k+2]
        x,y=NAMES[16+2*k:18+2*k]
        obj='gate box cabinet suitcase drawer closet locker chest'.split()[k]
        event='concert lecture flight meeting class ceremony race show'.split()[k]
        t,u=[str(v) for v in (k+1,k+4)]
        yield 'time',k,[f"The {event} began at exactly {q} a.m. today." for q in (t,u)], [f"The {event} {{}} at {q} a.m. today." for q in (t,u)],('started','did not start')
        yield 'state',k,[f"At noon the {obj} was {q}." for q in ('locked','unlocked')],[f"The {obj} {{}} {q} at noon." for q in ('locked','unlocked')],('was','was not')
        yield 'order',k,[f"{p} finished the race before {q}." for p,q in [(a,b),(b,a)]],[f"{q} {{}} the race after {p}." for p,q in [(a,b),(b,a)]],('finished','did not finish')
        yield 'role',k,[f"Only one of the two players won the match. {p} beat {q}." for p,q in [(x,y),(y,x)]],[f"{q} {{}} the match to {p}." for p,q in [(x,y),(y,x)]],('lost','did not lose')
        thing='violin guitar piano flute drum trumpet harp cello'.split()[k]
        yield 'unknown_yes',k,[f"{p} played the {thing} yesterday." for p in (a,b)],[f"{p} {{}} the {thing} yesterday." for p in (a,b)],('played','did not play')
        item='book pen map key coin bag ticket watch'.split()[k]
        yield 'unknown_no',k,[f"{p} did not buy a {item} on Monday." for p in (x,y)],[f"{p} {{}} a {item} on Monday." for p in (x,y)],('bought','did not buy')
def make():
    out=[]
    for kind,k,ps,hs,verbs in pairs():
        for neg in range(2):
            group=f'{kind}-{k}-{neg}'
            for i,j in [(0,0),(1,1),(0,1),(1,0)]:
                if kind.startswith('unknown'):
                    y=2 if i!=j else int((kind=='unknown_yes')!=bool(neg))
                else:y=int((i==j)!=bool(neg))
                out.append(dict(group=group,family=kind,block=k,neg=neg,i=i,j=j,premise=ps[i],hypothesis=hs[j].format(verbs[neg]),label=y))
    return out
def dump(rows):return ''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in rows).encode()
def digest(rows):return hashlib.sha256(dump(rows)).hexdigest()
def verify(rows):
    assert len(rows)==384 and len(set((r['premise'],r['hypothesis']) for r in rows))==384
    for a in range(0,len(rows),4):
        group=rows[a:a+4]
        assert len(set(x['group'] for x in group))==1
        for k in ('premise','hypothesis'):
            assert len(set(x[k] for x in group))==2
            for item in set(x[k] for x in group):
                assert len(set(x['label'] for x in group if x[k]==item))==2
        assert [x['label'] for x in group]==[group[0]['label']]*2+[group[2]['label']]*2
    for a in range(0,len(rows),8):
        for i in range(4):
            x,y=rows[a+i],rows[a+4+i]
            assert x['premise']==y['premise'] and y['label']==[1,0,2][x['label']]
            assert ' not ' not in x['hypothesis'] and ' not ' in y['hypothesis']
    return True
if __name__=='__main__':
    r=make();verify(r);print(digest(r))
    (HERE/'grids.jsonl').write_bytes(dump(r))
