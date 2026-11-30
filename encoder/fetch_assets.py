"""Fetch public, version-pinned model/data assets into this experiment folder only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import requests
from artifact_contract import pin_revision,atomic_json

ROOT = Path(__file__).resolve().parent
os.environ['HF_HOME'] = str(ROOT / 'hf_cache')
os.environ['HF_HUB_DISABLE_XET'] = '1'


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + '.partial')
        with requests.get(url, stream=True, timeout=(30, 120)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for block in r.iter_content(1024 * 1024): f.write(block)
        tmp.replace(path)
    return dict(url=url, path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                sha256=sha256(path))


def model(repo):
    folder = ROOT / 'models' / repo.split('/')[-1]
    source=folder/'SOURCE.json'
    if source.exists():
        existing=json.loads(source.read_text(encoding='utf-8'))
        if existing['repo']!=repo:raise ValueError('Model folder/repository mismatch')
        for rec in existing['files']:
            if sha256(ROOT/rec['path'])!=rec['sha256']:raise ValueError('Existing model changed: '+rec['path'])
        print('reuse pinned',repo,existing['revision'],flush=True)
        return existing
    info = requests.get('https://huggingface.co/api/models/' + repo, timeout=60)
    info.raise_for_status()
    info = info.json()
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder/'FETCH_REVISION.json').exists() and any((folder/name).exists() for name in ['config.json','model.safetensors','pytorch_model.bin']):
        raise RuntimeError('Unpinned partial model files found; preserve them and use a new verified model directory before fetching.')
    revision=pin_revision(folder,repo,info['sha'])
    if revision!=info['sha']:
        response=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}',timeout=60)
        response.raise_for_status();info=response.json()
    available = {x['rfilename'] for x in info['siblings']}
    weight = 'model.safetensors' if 'model.safetensors' in available else 'pytorch_model.bin'
    names = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'README.md', weight]
    records = []
    for name in names:
        if name in available:
            print('fetch', repo, name, flush=True)
            records.append(download(f'https://huggingface.co/{repo}/resolve/{revision}/{name}', folder / name))
    out = dict(repo=repo, revision=revision, files=records, local_dir=str(folder))
    atomic_json(folder/'SOURCE.json',out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', action='store_true')
    parser.add_argument('--clean', action='store_true', help='Raw pretrained models for fit-only teacher/base training')
    parser.add_argument('--skip-papers', action='store_true', help='Download only the assets used by the training code')
    args = parser.parse_args()
    records = []
    if not args.skip_papers:
        for key, url in dict(RMC='https://aclanthology.org/2023.eacl-main.129.pdf',
                             DMU='https://aclanthology.org/2024.findings-acl.132.pdf',
                             PASER='https://arxiv.org/pdf/2502.12594v3',
                             UniComp='https://aclanthology.org/2026.emnlp-main.2180.pdf').items():
            records.append(download(url, ROOT / 'sources' / (key + '.pdf')))
    if not args.clean or args.teacher:records.append(model('cross-encoder/nli-roberta-base'))
    if args.teacher: records.append(model('FacebookAI/roberta-large-mnli'))
    if args.clean:
        records.append(model('FacebookAI/roberta-base'))
        records.append(model('FacebookAI/roberta-large'))
    # Query train parquet URLs only; never request validation/test data.
    repo = 'nyu-mll/multi_nli'
    original_manifest=ROOT/'DATA_SOURCE.json'
    if original_manifest.exists():
        data_source=json.loads(original_manifest.read_text(encoding='utf-8'))
        if data_source['dataset']!=repo or data_source['split']!='train':raise ValueError('Dataset manifest mismatch')
        for rec in data_source['files']:
            if sha256(ROOT/rec['path'])!=rec['sha256']:raise ValueError('Existing dataset content changed')
        # Older download manifests may have only content hashes. Never invent a fresh repo revision for old bytes.
        print('reuse original train-file manifest; revision',data_source.get('revision','unverified_content_hash_only'),flush=True)
    else:
        if list((ROOT/'data').glob('mnli_train_*.parquet')):raise RuntimeError('Unattributed existing dataset files; preserve and verify before reuse')
        response=requests.get(f'https://huggingface.co/api/datasets/{repo}',timeout=60);response.raise_for_status();info=response.json()
        response=requests.get(f'https://huggingface.co/api/datasets/{repo}/parquet/default/train',timeout=60);response.raise_for_status()
        payload=response.json();urls=payload if isinstance(payload,list) else payload.get('parquet_files',[])
        train_files=[]
        for i,entry in enumerate(urls):
            url=entry if isinstance(entry,str) else entry['url']
            train_files.append(download(url,ROOT/'data'/f'mnli_train_{i}.parquet'))
        if not train_files:raise RuntimeError('No train parquet URLs; refusing another split fallback')
        data_source=dict(dataset=repo,revision=info.get('sha'),revision_scope='source repository revision observed at fetch; converted parquet content identified by SHA256',split='train',files=train_files)
        atomic_json(original_manifest,data_source)
    records.append(dict(**data_source,upstream_note='Public NLI checkpoints have trained on SNLI/MNLI; recovery isolation only.'))
    manifest=ROOT/('ASSETS_clean.json' if args.clean else 'ASSETS.json')
    if not manifest.exists():atomic_json(manifest,records)
    else:print('Existing asset manifest preserved; individual model SOURCE records remain authoritative.',flush=True)
    print('assets saved', len(records), flush=True)


if __name__ == '__main__':main()
