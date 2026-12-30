from pathlib import Path
import json,sys,hashlib
import tokenizers
from design import HERE,make,verify,dump,digest
p=HERE.parents[1]/'encoder'
r=make();verify(r)
assert dump(r)==(HERE/'grids.jsonl').read_bytes()
t=tokenizers.Tokenizer.from_file(str(p/'models/nli-roberta-base/tokenizer.json'))
t.no_padding();t.enable_truncation(max_length=128)
control=[json.loads(x) for x in (p/'cpu_pilot_data/fit.jsonl').read_bytes().splitlines()[:12]]
z=[t.encode(x['premise'],x['hypothesis']).ids for x in control+r]
(HERE/'local_tokens.json').write_text(json.dumps(dict(ids=[x['id'] for x in control],sha=digest(r),tokens=z)),encoding='utf8')
print('OK',digest(r),len(z),max(map(len,z[12:])))
train=sorted(map(json.loads,(p/'cpu_pilot_data/fit.jsonl').read_bytes().splitlines()),key=lambda x:hashlib.sha256(('v10:'+x['id']).encode()).digest())
fit=[x for y in range(3) for x in [u for u in train if u['label']==y][:256]]
assert len(fit)==768 and all(x['split']=='fit' for x in fit)
assert not {x['premise'].lower() for x in fit}&{x['premise'].lower() for x in r}
(HERE/'local_fit.json').write_text(json.dumps(dict(ids=[x['id'] for x in fit],labels=[x['label'] for x in fit],tokens=[t.encode(x['premise'],x['hypothesis']).ids for x in fit])),encoding='utf8')
