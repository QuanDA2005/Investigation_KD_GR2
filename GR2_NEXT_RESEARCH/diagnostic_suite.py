"""Reproducible cheap compression and candidate rescue diagnostics, train-qrels only.

Run from anywhere: python -B diagnostic_suite.py --out <NEW_DIRECTORY_UNDER_THIS_FOLDER>
All inputs are read-only. No model/encoder training or downloads are performed.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'GR2_Work'))
from gr2_data import load_data, load_vectors, file_sha256
from gr2_projection import fit_pca


def load_clean_data():
    return load_data(ROOT / 'GR2_Runtime/scifact', 'dev')


def create_output(path):
    path = path.resolve()
    if not path.is_relative_to(HERE):
        raise ValueError('All diagnostic writes must stay under GR2_NEXT_RESEARCH')
    path.mkdir(parents=True, exist_ok=False)
    return path


def dump(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def normalize(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(1e-12))


def quantize(x, mode, fixed_scale=None):
    x = np.asarray(x, np.float32)
    if mode == 'row':
        scale = np.maximum(np.max(np.abs(x), axis=1, keepdims=True)/127, 1e-12).astype(np.float32)
    elif mode == 'global':
        scale = (np.array([max(float(np.max(np.abs(x)))/127, 1e-12)], np.float32)
                 if fixed_scale is None else np.asarray(fixed_scale, np.float32))
    else:
        raise ValueError(mode)
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int8), scale


def reconstruct(packed, scale=None):
    return packed.astype(np.float32) if scale is None else packed.astype(np.float32) * scale


def payload_account(packed, scale=None, center=None, weight=None):
    vector_bytes = int(packed.nbytes)
    scale_bytes = 0 if scale is None else int(scale.nbytes)
    transform_bytes = sum(int(x.nbytes) for x in (center, weight) if x is not None)
    return {'dimensions': packed.shape[1], 'dtype': str(packed.dtype),
            'vector_bytes': vector_bytes, 'scale_bytes': scale_bytes,
            'index_bytes': vector_bytes + scale_bytes,
            'index_bytes_per_document': (vector_bytes + scale_bytes)/len(packed),
            'transform_bytes': transform_bytes,
            'index_plus_transform_bytes': vector_bytes + scale_bytes + transform_bytes,
            'excludes': ['doc IDs', 'archive headers', 'metadata JSON', 'reconstructed float32 search copy', 'encoder']}


def make_arm(name, docs, mode, center=None, weight=None):
    values = normalize((docs-center) @ weight) if weight is not None else normalize(docs)
    if mode in ('row', 'global'):
        packed, scale = quantize(values, mode)
    else:
        packed = values.astype(np.float16 if mode == 'fp16' else np.float32)
        scale = None
    return {'name': name, 'mode': mode, 'center': center, 'weight': weight,
            'packed': packed, 'scale': scale,
            'docs': normalize(reconstruct(packed, scale)),
            'payload': payload_account(packed, scale, center, weight)}


def query_transform(query, arm):
    values = normalize((query-arm['center']) @ arm['weight']) if arm['weight'] is not None else normalize(query)
    if arm['mode'] in ('row', 'global'):
        packed, scale = quantize(values, arm['mode'], arm['scale'] if arm['mode'] == 'global' else None)
    else:
        packed = values.astype(np.float16 if arm['mode'] == 'fp16' else np.float32)
        scale = None
    return normalize(reconstruct(packed, scale))


def stable_rank(scores, doc_ids, pool=None):
    pool = np.arange(len(doc_ids)) if pool is None else np.asarray(pool)
    return pool[np.lexsort((np.asarray(doc_ids)[pool], -np.asarray(scores)[pool]))]


def ranks_from_order(order):
    ranks = np.empty(len(order), np.int32)
    ranks[order] = np.arange(1, len(order)+1)
    return ranks


def rrf_rank(source_ranks, pool, doc_ids, c=60):
    # Sort contributions before summing: floating addition is source-order invariant.
    contributions = np.sort(np.stack([1/(c + r.astype(np.float64)) for r in source_ranks]), axis=0)
    return stable_rank(contributions.sum(axis=0), doc_ids, pool)


def metrics(top, gold, reference_top, doc_ids):
    top = list(map(int, top))
    gold = set(gold)
    found = gold.intersection(top)
    previous = gold.intersection(map(int, reference_top))
    discount = 1/np.log2(np.arange(2, len(top)+2))
    return {'ndcg': float(sum(discount[j] for j,d in enumerate(top) if d in gold)/discount[:min(len(gold),len(top))].sum()),
            'recall': len(found)/len(gold), 'hit': int(bool(found)),
            'gold': [doc_ids[d] for d in sorted(gold)],
            'lost_gold': [doc_ids[d] for d in sorted(previous-found)],
            'new_gold': [doc_ids[d] for d in sorted(found-previous)],
            'top': [doc_ids[d] for d in top]}


def summary(rows):
    return {**{m: float(np.mean([r[m] for r in rows])) for m in ('ndcg','recall','hit')},
            'queries': len(rows),
            'queries_losing_gold_vs_full': sum(bool(r['lost_gold']) for r in rows),
            'queries_gaining_gold_vs_full': sum(bool(r['new_gold']) for r in rows),
            'gold_documents_lost_vs_full': sum(len(r['lost_gold']) for r in rows),
            'gold_documents_gained_vs_full': sum(len(r['new_gold']) for r in rows)}


def paired_contrast(a, b):
    delta = np.array([x['ndcg']-y['ndcg'] for x,y in zip(a,b,strict=True)])
    rng = np.random.default_rng(951)
    boot = delta[rng.integers(len(delta), size=(3000,len(delta)))].mean(1)
    return {'delta_ndcg': float(delta.mean()),
            'paired_query_bootstrap95_conditional_on_fixed_arms': np.quantile(boot,[.025,.975]).tolist(),
            'win_tie_loss_queries': [int((delta>1e-10).sum()), int((abs(delta)<=1e-10).sum()), int((delta < -1e-10).sum())]}


def benchmark(arm, queries, doc_ids, repeats):
    samples = []
    for j in range(repeats+8):
        q = queries[j % len(queries):j % len(queries)+1]
        t0 = time.perf_counter()
        q = query_transform(q, arm)
        t1 = time.perf_counter()
        score = (q @ arm['docs'].T)[0]
        t2 = time.perf_counter()
        stable_rank(score, doc_ids)[:10]
        t3 = time.perf_counter()
        if j >= 8:
            samples.append([(t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000,(t3-t0)*1000])
    a = np.asarray(samples)
    return {**{name: {'p50_ms':float(np.percentile(a[:,i],50)), 'p95_ms':float(np.percentile(a[:,i],95))}
               for i,name in enumerate(('query_transform','float32_reconstructed_scan','stable_sort','total'))},
            'repeats':repeats, 'excluded':'encoder; initial document transform/reconstruction; disk I/O',
            'kernel':'float32 reconstructed cosine, no native fp16/int8 speed claim',
            'resident_reconstruction_bytes':int(arm['docs'].nbytes)}


def guard_official_test_access(event, args):
    if event == 'open':
        path = str(args[0]).replace('\\','/').lower()
        if path.endswith('/qrels/test.tsv'):
            raise PermissionError('Official test qrels must remain unopened in these diagnostics')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--benchmark',type=int,default=32)
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args()
    if args.benchmark < 1 or args.threads < 1:
        parser.error('Positive benchmark repeats and threads required')
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.addaudithook(guard_official_test_access)
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    data = load_clean_data()
    if (len(data.fit_ids),len(data.eval_ids)) != (640,165):
        raise ValueError('Unexpected split; expected original clean640/165')
    dense_path = ROOT/'GR2_Runtime/archived_sft20_vectors.npz'
    lex_path = ROOT/'GR2_Runtime/tfidf128.npz'
    dense, query, dense_meta = load_vectors(dense_path,data)
    lexical, lex_query, lex_meta = load_vectors(lex_path,data)
    center_t, basis_t = fit_pca(dense)
    center, basis = center_t.numpy(), basis_t.numpy()
    dense, query, lexical, lex_query = [x.numpy() for x in (dense,query,lexical,lex_query)]
    doc_ids = np.asarray(data.doc_ids)
    query_index = {q:i for i,q in enumerate(data.query_ids)}
    fit_indexes = [query_index[q] for q in data.fit_ids]
    dev_indexes = [query_index[q] for q in data.eval_ids]
    all_indexes = fit_indexes+dev_indexes
    q = query[all_indexes]
    lq = lex_query[all_indexes]
    ids = data.fit_ids+data.eval_ids
    golds = data.fit_gold+data.eval_gold
    splits = ['fit']*len(fit_indexes)+['dev']*len(dev_indexes)
    out = create_output(args.out)
    weights_dir = out/'payloads'
    weights_dir.mkdir()
    source_inputs = [dense_path,lex_path] + [ROOT/'GR2_Work'/name for name in ('gr2_data.py','gr2_projection.py','run_experiment.py')]
    input_hashes = {str(p.relative_to(ROOT)):file_sha256(p) for p in source_inputs}
    arms = [make_arm('full384_fp32',dense,'fp32'),
            make_arm('full384_fp16',dense,'fp16'),
            make_arm('full384_int8_row',dense,'row'),
            make_arm('pca64_fp32',dense,'fp32',center,basis[:,:64]),
            make_arm('pca128_fp16',dense,'fp16',center,basis[:,:128]),
            make_arm('pca256_int8_row',dense,'row',center,basis[:,:256]),
            make_arm('pca256_int8_global',dense,'global',center,basis[:,:256])]
    learned_provenance = {}
    for seed in (42,73):
        path = ROOT/f'GR2_Recheck_2026-11-19/dense/w64/seed_{seed}/projection_weights.npz'
        if not path.exists():
            raise FileNotFoundError(path)
        input_hashes[str(path.relative_to(ROOT))] = file_sha256(path)
        with np.load(path,allow_pickle=False) as z:
            for key in ('sft','random'):
                name = f'archived_{key}64_seed{seed}'
                arms.append(make_arm(name,dense,'fp32',z['input_mean'],z[key]))
                learned_provenance[name] = {'weights':str(path.relative_to(ROOT)),
                                           'kind':'archived 2-epoch fit-only supervised projection' if key=='sft' else 'archived random projection',
                                           'seed':seed,'new_training':False}
    manifest = {'status':'started','scope':'fit + clean165 custom dev; train qrels only; no official test claims',
                'sizes':{'documents':len(dense),'fit':len(fit_indexes),'dev':len(dev_indexes)},
                'fit_ids':data.fit_ids,'dev_ids':data.eval_ids,'excluded':data.excluded,
                'fingerprint':data.fingerprint,'official_test_qrels_opened':False,
                'official_test_qrels_access_guard':'process audit hook denies qrels/test.tsv',
                'inputs_sha256':input_hashes,'dense_metadata':dense_meta,'lexical_metadata':lex_meta,
                'code_sha256':{p.name:file_sha256(p) for p in (Path(__file__),HERE/'test_diagnostics.py')},
                'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                               'platform':platform.platform(),'torch_threads':args.threads},
                'pca_fit':'unsupervised all corpus document vectors; no query/qrel fit',
                'precision_recipe':'normalize float32 projected vector; pack; reconstruct float32; normalize; cosine. Same query/doc recipe. Global int8 query uses document global scale with clipping.',
                'learned_provenance':learned_provenance,
                'limitations':['TFIDF+TruncatedSVD128 is lexical proxy, not BM25',
                    'historical SFT20 encoder, one checkpoint seed, potentially historical custom-dev exposure',
                    'archived learned controls only two seeds; no new KD training',
                    'document index payload excludes IDs/archive overhead; transform bytes separately disclosed',
                    'latency uses pre-reconstructed float32 documents, not native compressed kernels',
                    'dev hypothesis judgments are exploratory; bootstrap query CI conditional on fixed arms']}
    dump(out/'manifest.started.json',manifest)
    h1_records, h1_results, timings, payloads = {}, {'fit':{},'dev':{}}, {}, {}
    reference = None
    with (out/'h1_perquery.jsonl').open('x',encoding='utf-8') as rows_out:
        for arm in arms:
            name = arm['name']
            scores = query_transform(q,arm) @ arm['docs'].T
            top = np.stack([stable_rank(row,doc_ids)[:10] for row in scores])
            if reference is None:
                reference = top.copy()
            records = []
            for i,(qid,gold,split) in enumerate(zip(ids,golds,splits,strict=True)):
                row = {'arm':name,'split':split,'qid':qid,**metrics(top[i],gold,reference[i],data.doc_ids)}
                rows_out.write(json.dumps(row)+'\n')
                records.append(row)
            h1_records[name] = records
            for split,sl in (('fit',slice(0,len(fit_indexes))),('dev',slice(len(fit_indexes),None))):
                h1_results[split][name] = summary(records[sl])
            timings[name] = benchmark(arm,q[len(fit_indexes):],doc_ids,args.benchmark)
            payloads[name] = arm['payload']
            save = {'docs':arm['packed']}
            for key in ('scale','center','weight'):
                if arm[key] is not None:
                    save[key] = arm[key]
            with (weights_dir/f'{name}.npz').open('xb') as f:
                np.savez(f,**save)
            print(f'H1 {name}: dev={h1_results["dev"][name]["ndcg"]:.6f}; bytes/doc={arm["payload"]["index_bytes_per_document"]:.6f}',flush=True)
    contrasts = {'fit':{},'dev':{}}
    for split,sl in (('fit',slice(0,len(fit_indexes))),('dev',slice(len(fit_indexes),None))):
        for a,b in [('pca128_fp16','pca64_fp32'),('pca256_int8_row','pca64_fp32'),
                    ('pca256_int8_global','pca64_fp32'),('full384_fp16','full384_fp32'),
                    ('full384_int8_row','full384_fp32')]:
            contrasts[split][a+'_minus_'+b] = paired_contrast(h1_records[a][sl],h1_records[b][sl])
    dump(out/'h1_compression.json',{'metrics':h1_results,'contrasts':contrasts,'payloads':payloads,'latency_cpu':timings})
    dense_scores = normalize(q) @ normalize(dense).T
    lex_scores = normalize(lq) @ normalize(lexical).T
    h2_records = {'fit':{},'dev':{}}
    coverage = {'fit':{},'dev':{}}
    invariance_checks = 0
    with (out/'h2_perquery.jsonl').open('x',encoding='utf-8') as f:
        for i,(qid,gold,split) in enumerate(zip(ids,golds,splits,strict=True)):
            orders = [stable_rank(dense_scores[i],doc_ids),stable_rank(lex_scores[i],doc_ids)]
            full_ranks = [ranks_from_order(order) for order in orders]
            for depth in (10,100):
                pool = np.unique(np.concatenate([o[:depth] for o in orders]))
                pool_orders = [stable_rank(s,doc_ids,pool) for s in (dense_scores[i],lex_scores[i])]
                pool_ranks = []
                truncated_ranks = []
                for order,global_rank in zip(pool_orders,full_ranks,strict=True):
                    r = np.full(len(doc_ids),np.inf)
                    r[order] = np.arange(1,len(order)+1)
                    pool_ranks.append(r)
                    truncated_ranks.append(np.where(global_rank<=depth,global_rank,np.inf))
                rankings = {'dense_same_pool':pool_orders[0], 'lexical_same_pool':pool_orders[1],
                            'rrf_full_depth_rank':rrf_rank(full_ranks,pool,doc_ids),
                            'rrf_pool_rank':rrf_rank(pool_ranks,pool,doc_ids),
                            'rrf_truncated_sources':rrf_rank(truncated_ranks,pool,doc_ids)}
                for ranks in (full_ranks,pool_ranks,truncated_ranks):
                    a = rrf_rank(ranks,pool,doc_ids)
                    b = rrf_rank(ranks[::-1],pool[::-1],doc_ids)
                    if not np.array_equal(a,b):
                        raise AssertionError('RRF source/pool order changed output')
                    invariance_checks += 1
                relevant = set(gold)
                covered = relevant.intersection(pool.tolist())
                oracle_recall = min(10,len(covered))/len(relevant)
                discounts = 1/np.log2(np.arange(2,12))
                oracle_ndcg = float(discounts[:min(10,len(covered))].sum()/discounts[:min(10,len(gold))].sum())
                cov = {'qid':qid,'pool_size':len(pool),'coverage_recall':len(covered)/len(relevant),
                       'oracle_recall_at10':oracle_recall,'oracle_ndcg_at10':oracle_ndcg,
                       'dense_at_source_depth_coverage_recall':len(relevant.intersection(orders[0][:depth]))/len(relevant),
                       'lexical_at_source_depth_coverage_recall':len(relevant.intersection(orders[1][:depth]))/len(relevant),
                       'lexical_adds_gold_beyond_dense_top10': bool(relevant.intersection(orders[1][:depth])-relevant.intersection(orders[0][:10])),
                       'lexical_rescues_dense_no_hit_at10':not bool(relevant.intersection(orders[0][:10])) and bool(relevant.intersection(orders[1][:depth])),
                       'lexical_adds_gold_beyond_dense_at_source_depth':bool(relevant.intersection(orders[1][:depth])-relevant.intersection(orders[0][:depth])),
                       'lexical_rescues_dense_no_hit_at_source_depth':not bool(relevant.intersection(orders[0][:depth])) and bool(relevant.intersection(orders[1][:depth])),
                       'gold_in_pool':[data.doc_ids[d] for d in sorted(covered)]}
                coverage[split].setdefault(str(depth),[]).append(cov)
                for method,order in rankings.items():
                    name = f'union{depth}_{method}'
                    row = {'arm':name,'split':split,'qid':qid,'pool_depth':depth,'pool_size':len(pool),
                           **metrics(order[:10],gold,reference[i],data.doc_ids),**{'coverage':cov}}
                    h2_records[split].setdefault(name,[]).append(row)
                    f.write(json.dumps(row)+'\n')
    h2_results, h2_contrasts, coverage_result = {}, {}, {}
    for split in ('fit','dev'):
        h2_results[split] = {name:summary(rows) for name,rows in h2_records[split].items()}
        h2_contrasts[split] = {}
        for depth in (10,100):
            for method in ('rrf_full_depth_rank','rrf_pool_rank','rrf_truncated_sources'):
                name = f'union{depth}_{method}'
                h2_contrasts[split][name+'_minus_dense_same_pool'] = paired_contrast(h2_records[split][name],h2_records[split][f'union{depth}_dense_same_pool'])
        coverage_result[split] = {}
        for depth,rows in coverage[split].items():
            coverage_result[split][depth] = {'queries':len(rows),
                **{key:float(np.mean([r[key] for r in rows])) for key in ('pool_size','coverage_recall','oracle_recall_at10','oracle_ndcg_at10','dense_at_source_depth_coverage_recall','lexical_at_source_depth_coverage_recall')},
                **{key:sum(r[key] for r in rows) for key in ('lexical_adds_gold_beyond_dense_top10','lexical_rescues_dense_no_hit_at10','lexical_adds_gold_beyond_dense_at_source_depth','lexical_rescues_dense_no_hit_at_source_depth')}}
    dump(out/'h2_rescue.json',{'metrics':h2_results,'contrasts':h2_contrasts,'coverage_upper_bounds':coverage_result,
                            'source_and_candidate_order_invariance_checks':invariance_checks,
                            'candidate_recipe':'union of dense and TFIDF128 proxy topdepth; identical pool for all scorers; no gold injected',
                            'rrf_recipe':'c=60; global full-depth rank / within-union rank / truncated source ranks controls; stable docID tie',
                            'coverage_warning':'Oracle upper bounds use gold labels and are not a trained ranker or KD outcome'})
    manifest.update(status='complete',seconds_excluding_cache_encoder=time.perf_counter()-started,
                    source_order_invariance_checks=invariance_checks)
    dump(out/'manifest.json',manifest)
    print(f'COMPLETE {out}',flush=True)


if __name__ == '__main__':
    main()
