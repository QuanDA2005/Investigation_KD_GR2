"""Read-only artifact audit; writes its own report, never reads test qrels."""
import hashlib, itertools, json, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'GR2_Work'))
import torch
from gr2_data import load_data, load_vectors
from gr2_projection import Config, fit_pca, prepare_boundary
import audit_scifact_rankings as audit

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

out = {}
archive = ROOT / 'GR2_Work_2026-11-15.zip'
with zipfile.ZipFile(archive) as z:
    files = [i for i in z.infolist() if not i.is_dir()]
    differences, missing = [], []
    for i in files:
        name = i.filename.replace('\\', '/')
        p = ROOT / name if name.startswith('GR2_Work/') else ROOT / 'GR2_Work' / name
        if not p.exists(): missing.append(name)
        elif p.read_bytes() != z.read(i): differences.append(name)
    out['work_zip'] = dict(sha256=sha(archive), files=len(files), bad_crc=z.testzip(),
                           missing_local=missing, different_local=differences)
torch.set_num_threads(4)
data = load_data(ROOT / 'GR2_Runtime/scifact', 'dev')
docs, queries, meta = load_vectors(ROOT / 'GR2_Runtime/archived_sft20_vectors.npz', data)
out['split'] = dict(documents=len(data.doc_ids), fit=len(data.fit_ids), dev=len(data.eval_ids), excluded=data.excluded)
out['provenance'] = {}
manifest = json.loads((ROOT / 'GR2_Work/logs/archived_dense_cpu/manifest.json').read_text())
out['provenance']['cache_matches'] = sha(ROOT / 'GR2_Runtime/archived_sft20_vectors.npz') == manifest['key']['cache_sha256']
out['provenance']['code_matches'] = {n:sha(ROOT/'GR2_Work'/n)==h for n,h in manifest['key']['code_sha256'].items()}
out['provenance']['data_matches'] = data.fingerprint == manifest['key']['data']
qindex = {q:i for i,q in enumerate(data.query_ids)}
fit = queries[[qindex[q] for q in data.fit_ids]]
center, axes = fit_pca(docs)
out['recomputed_screen'] = {}
for width in (64,128):
    *_, counts = prepare_boundary(docs,fit,data.fit_gold,center,axes[:,:width],Config(),42)
    out['recomputed_screen'][str(width)] = counts
with zipfile.ZipFile('archives/GR2_FULL_REVIEW.zip') as z:
    frozen = audit.read_results(z,'D03_frozen_full_dev_error_cases.json')
    rankings = {'s':audit.index_rows(frozen['sentence-transformers/all-MiniLM-L6-v2']),
                't':audit.index_rows(frozen['sentence-transformers/all-mpnet-base-v2']),
                'b':audit.index_rows(audit.read_results(z,'D04_bm25_full_dev_ranked.json'))}
    out['rrf_source_order_sensitivity'] = {}
    for n in (2,3):
        for order in itertools.permutations('stb',n):
            if n == 2 and set(order) != {'s','b'}: continue
            values = [audit.ndcg(audit.rrf(*(rankings[k][q][0] for k in order)),rankings['s'][q][1]) for q in rankings['s']]
            out['rrf_source_order_sensitivity'][''.join(order)] = float(np.mean(values))
    sft = audit.read_results(z,'D07_sft20_error_cases.json')
    out['sft_archive_structure'] = type(sft).__name__
old = json.loads((ROOT/'audit_scifact_rankings.json').read_text())
new = json.loads((ROOT/'audit_scifact_rankings_recheck_2026-11-19.json').read_text())
out['ranking_audit_exact_json_match'] = old == new
out['saved_query_means'] = {}
for seed in (42,73):
    rows = [json.loads(s) for s in (ROOT/f'GR2_Work/logs/archived_dense_cpu/w64/seed_{seed}/queries.jsonl').read_text().splitlines()]
    arms = sorted({r['arm'] for r in rows})
    out['saved_query_means'][str(seed)] = {a: {m:float(np.mean([r[m] for r in rows if r['arm']==a])) for m in ('ndcg','recall')} for a in arms}
dest = ROOT/'GR2_Recheck_2026-11-19/artifact_audit.json'
dest.parent.mkdir(exist_ok=True)
dest.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,indent=2))
