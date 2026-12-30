"""Small offline FP32 RoBERTa inference path for the separate legacy CPU pilot.
Only NumPy and local safetensors. Check against archived logits before scoring."""
import numpy as np, math, json, hashlib, time
from design import HERE,make,verify,digest
p=HERE.parents[1]/'encoder'
base=p/'models/nli-roberta-base'
old=p/'studies/cpu_public_checkpoint_pilot_v1'
tok=json.loads((HERE/'local_tokens.json').read_text('utf8'))
rows=make();verify(rows);assert tok['sha']==digest(rows)
ids=tok['tokens']
def read(path):
    f=path/'model.safetensors'
    cfg=json.loads((path/'config.json').read_bytes())
    assert list(cfg['id2label'][str(k)] for k in range(3))==['contradiction','entailment','neutral']
    assert cfg['layer_norm_eps']==1e-5 and cfg['hidden_act']=='gelu' and cfg['hidden_size']==768
    with f.open('rb') as file:
        n=int.from_bytes(file.read(8),'little');keys=json.loads(file.read(n))
    return {k:np.memmap(f,dtype='<f4',offset=8+n+v['data_offsets'][0],shape=tuple(v['shape']),mode='r') for k,v in keys.items() if k!='__metadata__' and v['dtype']=='F32'}
def dense(x,k):return x@w[k+'.weight'].T+w[k+'.bias']
def norm(x,k):
    y=x-x.mean(-1,keepdims=True)
    return y/np.sqrt((y*y).mean(-1,keepdims=True)+1e-5)*w[k+'.weight']+w[k+'.bias']
def gelu(x):
    # Abramowitz-Stegun erf approximation, max absolute erf error ~1.5e-7.
    a=np.abs(x)*np.float32(0.7071067811865476)
    t=1/(1+.3275911*a)
    poly=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t
    return x*.5*(1+np.sign(x)*(1-poly*np.exp(-a*a)))
def forward(batch,layers):
    n=len(batch);l=max(map(len,batch))
    a=np.array([x+[1]*(l-len(x)) for x in batch])
    tag='roberta.embeddings.'
    x=w[tag+'word_embeddings.weight'][a]+w[tag+'token_type_embeddings.weight'][0]+w[tag+'position_embeddings.weight'][np.arange(l)+2]
    x=norm(x,tag+'LayerNorm')
    outs=[]
    for i in range(max(layers)):
        k=f'roberta.encoder.layer.{i}.'
        q,k1,v=[dense(x,k+'attention.self.'+key).reshape(n,l,12,64).transpose(0,2,1,3) for key in ['query','key','value']]
        z=q@k1.swapaxes(-2,-1)/8
        z=np.where(a[:,None,None,:]==1,-1e9,z)
        z=np.exp(z-z.max(-1,keepdims=True));z/=z.sum(-1,keepdims=True)
        merged=(z@v).transpose(0,2,1,3).reshape(n,l,768)
        h=norm(x+dense(merged,k+'attention.output.dense'),k+'attention.output.LayerNorm')
        x=norm(h+dense(gelu(dense(h,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
        if i+1 in layers:
            cls=x[:,0,:];mid=np.tanh(dense(cls,'classifier.dense'))
            outs.append(np.concatenate([dense(mid,'classifier.out_proj'),cls,mid],axis=1))
    return np.stack(outs,axis=1)
def predict(lines,layers):
    order=np.argsort(list(map(len,lines)))
    return np.concatenate([forward([lines[j] for j in order[i:i+12]],layers) for i in range(0,len(lines),12)])[np.argsort(order)]
started=time.time()
w=read(base)
with np.load(p/'cpu_pilot_cache/full_fit.npz',allow_pickle=False) as cache:
    assert list(cache['ids'][:12])==tok['ids']
    y=predict(ids[:12],[12])[:,0,:3]
    error=float(abs(y-cache['logits'][:12]).max());print('control',error,flush=True)
    assert error<.002
import sys
if __name__=='__main__' and '--natural' in sys.argv:
    data=json.loads((HERE/'local_fit.json').read_bytes())
    assert len(data['tokens'])==768
    feats=[]
    for i in range(0,768,96):
        feats.append(predict(data['tokens'][i:i+96],[6,8,12]))
        print('natural',i+96,time.time()-started,flush=True)
    np.savez(HERE/'local_natural.npz',features=np.concatenate(feats),labels=data['labels'],ids=data['ids'])
    sys.exit()
for mode,path,layers in ([('public',base,[6,8,12]),('old_ce',old/'random_ce/model',[8]),('old_kd',old/'random_kd/model',[8])] if __name__=='__main__' else []):
    if mode!='public':w=read(path)
    print('running',mode,flush=True)
    o=predict(ids[12:],layers);assert np.isfinite(o).all()
    np.savez(HERE/('local_'+mode+'.npz'),features=o,sha=tok['sha'],control_error=error)
    print(mode,o.shape,'seconds',time.time()-started,flush=True)
