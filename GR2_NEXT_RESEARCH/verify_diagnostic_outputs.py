"""Verify complete diagnostic outputs against sources and packed array bytes."""
import argparse
import json
from pathlib import Path

import numpy as np

from diagnostic_suite import ROOT, HERE, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(HERE):
        raise ValueError('Run must be under GR2_NEXT_RESEARCH')
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    compression = json.loads((run/'h1_compression.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'complete'
    assert manifest['official_test_qrels_opened'] is False
    for name,digest in manifest['inputs_sha256'].items():
        assert file_sha256(ROOT/name) == digest, name
    for name,digest in manifest['code_sha256'].items():
        assert file_sha256(HERE/name) == digest, name
    counts = {}
    for name in ('h1_perquery.jsonl','h2_perquery.jsonl'):
        with (run/name).open(encoding='utf-8') as f:
            counts[name] = sum(1 for line in f)
    assert counts == {'h1_perquery.jsonl':8855,'h2_perquery.jsonl':8050}, counts
    for name,payload in compression['payloads'].items():
        with np.load(run/'payloads'/f'{name}.npz',allow_pickle=False) as z:
            assert sum(z[key].nbytes for key in z.files) == payload['index_plus_transform_bytes'], name
    print(json.dumps({'verification':'PASS','input_hashes':len(manifest['inputs_sha256']),
                      'perquery_counts':counts,'packed_payloads':len(compression['payloads']),
                      'official_test_qrels_opened':False}))


if __name__ == '__main__':
    main()
