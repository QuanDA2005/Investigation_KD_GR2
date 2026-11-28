"""Small content contracts used by caches, downloads and resumable runs."""
import hashlib
import json
import time
from pathlib import Path


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def rows_digest(rows):
    h=hashlib.sha256()
    for r in rows:h.update((json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode())
    return h.hexdigest()


def model_digest(folder):
    names=['config.json','model.safetensors','pytorch_model.bin','tokenizer.json','tokenizer_config.json',
           'special_tokens_map.json','vocab.json','merges.txt']
    return {name:file_digest(Path(folder)/name) for name in names if (Path(folder)/name).is_file()}


def pin_revision(folder,repo,current):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'FETCH_REVISION.json'
    if path.exists():
        data=json.loads(path.read_text(encoding='utf-8'))
        if data['repo']!=repo:raise ValueError('Pinned model repository mismatch')
        return data['revision']
    atomic_json(path,dict(repo=repo,revision=current))
    return current


def rewind_log(path,step):
    path=Path(path)
    if not path.exists():return
    records=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    tail=[r for r in records if r['step']>step];kept=[r for r in records if r['step']<=step]
    if tail:
        archive=path.parent/f'abandoned_attempt_{time.time_ns()}.jsonl'
        archive.write_text(''.join(json.dumps(r)+'\n' for r in tail),encoding='utf-8')
    # Earlier complete checkpoint steps remain unique; interrupted uncheckpointed work is preserved separately.
    by_step={r['step']:r for r in kept}
    path.write_text(''.join(json.dumps(by_step[k])+'\n' for k in sorted(by_step)),encoding='utf-8')


def bind_cache(path,metadata,rows):
    path=Path(path)
    binding=dict(cache_sha256=file_digest(path),rows_sha256=rows_digest(rows),
        model_files_sha256=model_digest(metadata['model']),retained_layers=metadata['retained_layers'],
        canonical_order=metadata['canonical_order'],max_length=metadata['max_length'])
    atomic_json(path.with_suffix('.binding.json'),binding)
    return binding


def validate_cache(path,metadata,rows):
    path=Path(path);record=path.with_suffix('.binding.json')
    if not record.exists():raise ValueError('Cache lacks content binding/completion marker: '+str(path))
    expected=json.loads(record.read_text(encoding='utf-8'))
    actual=dict(cache_sha256=file_digest(path),rows_sha256=rows_digest(rows),
        model_files_sha256=model_digest(metadata['model']),retained_layers=metadata['retained_layers'],
        canonical_order=metadata['canonical_order'],max_length=metadata['max_length'])
    if expected!=actual:raise ValueError('Cache/model/data content changed: '+str(path))
    return expected


def quarantine_incomplete(path,root):
    path=Path(path).resolve();root=Path(root).resolve()
    dest=path.with_name(path.name+'_incomplete_'+str(time.time_ns()))
    if not path.is_relative_to(root) or not dest.is_relative_to(root):raise ValueError('Quarantine path outside experiment root')
    path.rename(dest)
    return dest
