"""Reference choice sensitivity. Use original warmup F as the fixed reference, not F+."""
from audit_errors import *
with zipfile.ZipFile(path) as z:
    out={}
    for m in ['full12','suffix','even']:
        for o in (['ce'] if m=='full12' else ['ce','kd','gated_kd']):
            models=load(m,o,z)
            actions=[]
            for a,b in zip(full,models):
                # Missed by the small model only / missed by the unpruned control only on F-correct items
                avoid=sum(ok(a[i]) and not ok(b[i]) for i in base_ok)
                benefit=sum(ok(b[i]) and not ok(a[i]) for i in base_ok)
                ca=sum(not ok(a[i]) for i in base_ok)
                cb=sum(not ok(b[i]) for i in base_ok)
                assert avoid-benefit==cb-ca
                actions.append(dict(reference_loss=ca,candidate_loss=cb,additional_loss=avoid,avoided_loss=benefit,difference=cb-ca))
            out[m+'_'+o]=dict(rows=actions,mean={k:st.mean(x[k] for x in actions) for k in actions[0]})
            print(m,o,out[m+'_'+o]['mean'])
    p=here/'deployed.json'
    if not p.exists():p.write_text(json.dumps(out,indent=2))
    else:assert json.loads(p.read_text())==out
