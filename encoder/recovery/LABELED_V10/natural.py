import numpy as np
from design import HERE,make,digest
from measure import evaluate,csvtext
x=np.load(HERE/'local_public.npz',allow_pickle=False);assert x['sha'].item()==digest(make())
f=np.load(HERE/'local_natural.npz',allow_pickle=False)
assert len(set(f['ids']))==768 and np.bincount(f['labels']).tolist()==[256]*3
allm=[];allp=[]
for j,name in enumerate(['public_cut6','public_cut8','public12']):
    m,p=evaluate(name,make(),x['features'][:,j],(f['features'][:,j],f['labels']))
    allm.extend(u for u in m if u['readout'].startswith('fit_'))
    allp.extend(u for u in p if u['readout'].startswith('fit_'))
for u in allm:
    if u['family']=='all' and u['neg']==-1:print(u)
(HERE/'natural_metrics.csv').write_bytes(csvtext(allm).encode())
(HERE/'natural_predictions.csv').write_bytes(csvtext(allp).encode())
