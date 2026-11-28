"""Exploratory cached projection factorial. Never opens official test qrels.
Two 32-negative mining recipes x CE/real dense KD/permuted dense KD/lexical KD.
Frozen SFT20 self-teacher is not pristine MiniLM nor external MPNet distillation.
"""
import argparse, json, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'GR2_Work'))
from gr2_data import load_data, load_vectors, file_sha256
from gr2_projection import Config, Panel, fit_pca, project, train_projection, evaluate, rank

def make_panel(dense, lexical, gold, hybrid):
    ds, ls = rank(dense, dense.shape[1]).tolist(), rank(lexical, 32).tolist()
    rows = []
    for d, l, g in zip(ds, ls, gold, strict=True):
        g = set(g)
        choices = list(dict.fromkeys(([x for x in d if x not in g][:16]
                     + [x for x in l if x not in g][:16]) if hybrid else []))
        for x in d:
            if x not in g and x not in choices and len(choices) < 32:
                choices.append(x)
        rows.append(sorted(g) + choices[:32])
    width = max(map(len, rows))
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    valid, positive = torch.zeros_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)
    for i, (r, g) in enumerate(zip(rows, gold, strict=True)):
        ids[i, :len(r)] = torch.tensor(r)
        valid[i, :len(r)] = True
        positive[i, :len(g)] = True
    return Panel(ids, valid, positive)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', default='42,73,101')
    p.add_argument('--epochs', type=int, default=2)
    a = p.parse_args()
    a.out = a.out.resolve()
    if not a.out.is_relative_to(ROOT / 'GR2_NEXT_RESEARCH'):
        p.error('Output must stay inside GR2_NEXT_RESEARCH')
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    data = load_data(ROOT / 'GR2_Runtime/scifact', 'dev')
    paths = [ROOT / 'GR2_Runtime' / n for n in ('archived_sft20_vectors.npz', 'tfidf128.npz')]
    docs, qs, dm = load_vectors(paths[0], data)
    ld, lq, lm = load_vectors(paths[1], data)
    qidx = {q:i for i,q in enumerate(data.query_ids)}
    fi, di = ([qidx[q] for q in ids] for ids in (data.fit_ids, data.eval_ids))
    dense, lex = qs[fi] @ docs.T, lq[fi] @ ld.T
    center, basis = fit_pca(docs)
    cfg = Config(epochs=a.epochs, benchmark=0)
    seeds = [int(s) for s in a.seeds.split(',')]
    spec = {'status':'started', 'scope':'exploratory clean-dev; NO official test',
        'encoder':dm, 'lexical':lm, 'fit':len(fi), 'dev':len(di),
        'mining':['dense32','dense16_lexical16_fill_dense'],
        'arms':['sft','dense_center','permuted_dense_center','lexical_center'],
        'teacher_warning':'Frozen SFT20 self-compression teacher, not MPNet/pristine',
        'seeds':seeds,'epochs':a.epochs,'width':64,'negative_budget':32,
        'config':vars(cfg),'cache_sha256':{str(x.relative_to(ROOT)):file_sha256(x) for x in paths},
        'code_sha256':file_sha256(Path(__file__)), 'data':data.fingerprint,
        'hypotheses':{'mining':'hybrid pool versus dense pool under CE only',
        'scores':'real dense/lexical scores versus CE and candidate-permuted scores on identical pool'},
        'selection':'No hyperparameter tuning. Report all seeds and arms, including negatives.'}
    (a.out/'design_before_run.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    records, summaries = {}, {}
    reference = qs[di] @ docs.T
    for hybrid in (False, True):
        mining = 'hybrid32' if hybrid else 'dense32'
        panel = make_panel(dense,lex,data.fit_gold,hybrid)
        np.savez(a.out/f'{mining}_pool.npz',ids=panel.ids.numpy(),valid=panel.valid.numpy(),gold=panel.gold.numpy(),fit_ids=data.fit_ids)
        for seed in seeds:
            target_dense, target_lex = dense.gather(1,panel.ids), lex.gather(1,panel.ids)
            generator = torch.Generator().manual_seed(seed+991)
            permuted = target_dense.clone()
            for i in range(len(fi)):
                n = int(panel.valid[i].sum())
                permuted[i,:n] = target_dense[i,torch.randperm(n,generator=generator)]
            for arm, target in [('sft',target_dense),('dense_center',target_dense),
                                ('permuted_dense_center',permuted),('lexical_center',target_lex)]:
                w, log = train_projection(docs,qs[fi],panel,target,center,basis[:,:64],None,
                         'sft' if arm=='sft' else 'center',cfg,seed)
                found = evaluate(project(qs[di],center,w) @ project(docs,center,w).T,
                                 reference,data.eval_gold,10,3)
                key = f'{mining}/{arm}/seed_{seed}'
                records[key] = [{**r,'qid':qid} for r,qid in zip(found,data.eval_ids,strict=True)]
                summaries[key] = {'ndcg':float(np.mean([r['ndcg'] for r in found])),
                    'recall':float(np.mean([r['recall'] for r in found])), 'train':log}
                np.savez(a.out/f'{mining}_{arm}_{seed}.npz',input_mean=center.numpy(),weight=w.numpy())
                print(key,summaries[key]['ndcg'],flush=True)
    # Paired query bootstrap, averaged across seeds; not a test of generalization across corpora.
    contrasts = {}
    rng = np.random.default_rng(123)
    draw = rng.integers(len(di),size=(3000,len(di)))
    def compare(label, left, right):
        deltas = np.array([[r['ndcg'] for r in records[f'{left}/seed_{s}']] for s in seeds])-np.array([[r['ndcg'] for r in records[f'{right}/seed_{s}']] for s in seeds])
        means = deltas.mean(0)
        contrasts[label] = {'ndcg_delta':float(means.mean()),'per_seed':deltas.mean(1).tolist(),
            'ci95_queries_given_seeds':np.quantile(means[draw].mean(1),[.025,.975]).tolist()}
    compare('mining_CE','hybrid32/sft','dense32/sft')
    for pool in ('dense32','hybrid32'):
        for arm in ('dense_center','permuted_dense_center','lexical_center'):
            compare(pool+'/'+arm+'_minus_CE',pool+'/'+arm,pool+'/sft')
        compare(pool+'/real_minus_permuted',pool+'/dense_center',pool+'/permuted_dense_center')
    with (a.out/'per_query.jsonl').open('x',encoding='utf-8') as f:
        for arm, rows in records.items():
            for r in rows: f.write(json.dumps({'arm':arm,**r},default=float)+'\n')
    result = {**spec,'status':'complete','summary':summaries,'contrasts':contrasts,
              'output_doc_ids':'Integer indices into sorted data.doc_ids, not literal doc IDs',
              'inference_limit':'No encoder training, no BM25, no external teacher, no official test.'}
    (a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
