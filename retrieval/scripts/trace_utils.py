"""Vietnamese educational tracing, lightweight and opt-in.

Every number described as a toy example must be labeled as such.
The printouts are readable *shapes and short previews*, NOT internal chain-of-thought
of the model. Full transformers execute many operations that are not traced here.
"""
from __future__ import annotations
import numpy as np
PAUSE_BETWEEN_STAGES=False


def section(i, title, why=''):
    print('\n'+'='*83, flush=True)
    print(f'[BUOC {i}] {title}', flush=True)
    if why:print('  TAI SAO:',why,flush=True)
    print('='*83,flush=True)
    if PAUSE_BETWEEN_STAGES:
        try:input('  [NHAN ENTER DE XEM BUOC TIEP THEO] ')
        except EOFError:pass


def explain(name, value, max_items=8, precision=4):
    """Shape/dtype/device and a bounded preview for Numpy/Torch arrays."""
    try:
        import torch
        if isinstance(value,torch.Tensor):
            v=value.detach().cpu().float() if value.is_floating_point() else value.detach().cpu()
            a=v.numpy(); device=str(value.device)
        else:
            a=np.asarray(value);device='CPU / NumPy'
        flat=a.flatten()[:max_items]
        print(f'  {name}: shape={tuple(a.shape)} dtype={a.dtype} device={device}',flush=True)
        print(f'    nhin truoc <= {max_items} gia tri: {np.array2string(flat,precision=precision,separator=",")}',flush=True)
        if a.size and np.issubdtype(a.dtype,np.number):
            print(f'    min={a.min():.5g} max={a.max():.5g} mean={a.mean():.5g}',flush=True)
    except Exception as ex:
        print(f'  {name}: {str(value)[:180]}  [Khong in duoc thong ke: {ex}]',flush=True)


def text_preview(label,text,maxchars=230):
    t=' '.join(str(text).split());print(f'  {label}: {t[:maxchars]}'+('...' if len(t)>maxchars else ''),flush=True)


def token_details(model,text,device='cpu',header='TOKENIZATION'):
    """Non-training read of tokenizer internals (no training model state changes)."""
    section('TOKEN',header,'Text -> token strings -> integer IDs + masks + padded tensors')
    text_preview('Van ban goc',text)
    # Use the *same* SentenceTransformer tokenization as actual model inference/training
    batch=model.tokenize([text]);ids=batch['input_ids'][0].detach().cpu().tolist()
    tokenizer=getattr(model,'tokenizer',None)
    if tokenizer is None:
        first=model._first_module();tokenizer=getattr(first,'tokenizer',None)
    if tokenizer is not None:
        tokens=tokenizer.convert_ids_to_tokens(ids)
        print('  tokens:',tokens[:40], '...' if len(tokens)>40 else '',flush=True)
    explain('input_ids',batch['input_ids']);explain('attention_mask',batch['attention_mask'])
    if 'token_type_ids' in batch:explain('token_type_ids',batch['token_type_ids'])
    print('  Giai thich: token IDs la CHI SO trong vocabulary, khong phai embedding vectors.',flush=True)
    print('  attention_mask: 1=token that, 0=padding; tu dong bo qua padding khi pooling.',flush=True)
    print('  Citation: Sentence-BERT https://aclanthology.org/D19-1410/; BERT https://aclanthology.org/N19-1423/',flush=True)
    return batch


def model_forward_details(model,text,device='cpu'):
    """Show exact SentenceTransformer modules and intermediary features for one sample."""
    import torch
    section('MODEL','FORWARD QUA MO HINH THAT','Nhin tong the tung Module; Transformer ben trong van gom nhieu linear/attention/layernorm layers')
    batch=token_details(model,text,device=device)
    features={k:v.to(device) for k,v in batch.items()}
    previous=model.training
    model.eval()
    with torch.no_grad():
        for i,(name,module) in enumerate(model.named_children(),start=1):
            print(f'\n  Module {i}: {name} = {module.__class__.__name__}',flush=True)
            features=module(features)
            for key in ('token_embeddings','attention_mask','sentence_embedding'):
                if key in features: explain(key,features[key],max_items=5)
    if previous:model.train()
    explain('FINAL embedding',features['sentence_embedding'],max_items=10)
    emb=features['sentence_embedding'].detach().cpu().float().numpy()
    print('  FINAL norm truoc normalize ngoai:',np.linalg.norm(emb,axis=1),flush=True)
    print('  Luu y: trace nay duoc chay trong eval/no_grad de KHONG vo tinh huan luyen.',flush=True)
    return emb
