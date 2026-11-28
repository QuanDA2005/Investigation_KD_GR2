"""Explicit one-time content seal of this session's pre-review feasibility caches, preserving originals."""
import json
from pathlib import Path
from artifact_contract import bind_cache

ROOT=Path(__file__).resolve().parent


def main():
    records=[]
    for folder in ['cpu_pilot_cache','cpu_screen_cache']:
        for file in sorted((ROOT/folder).glob('*_fit.npz')):
            metadata=json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
            rows=[json.loads(line) for line in (Path(metadata['data_dir'])/'fit.jsonl').read_text(encoding='utf-8').splitlines()]
            if not file.with_suffix('.binding.json').exists():bind_cache(file,metadata,rows)
            records.append(file.relative_to(ROOT).as_posix())
    (ROOT/'LEGACY_CACHE_SEAL.json').write_text(json.dumps(dict(files=records,
        scope='Bindings added after cache generation during this session, before final handover. Original NPZ/metadata unchanged; not retroactive cryptographic proof of earlier state.'),indent=2),encoding='utf-8')
    print('Content bindings added/preserved:',len(records))


if __name__=='__main__':main()
