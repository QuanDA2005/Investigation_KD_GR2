"""Rebuild the previous splits in a fresh local subdirectory and verify the new reserve before PC use."""
import study as g
from study import r,Path
import experiment,tempfile
from types import SimpleNamespace
experiment.ROOT=g.V2.parent/'encoder'
raw=experiment.ROOT/'data/mnli_train_0.parquet'
assert r.file_digest(raw)=='1c1de03640b168e410aabfca19e7cc2f3dfcd7f0e126e935674e56fb102c4529'
with tempfile.TemporaryDirectory(dir=g.ROOT) as tmp:
    d=Path(tmp)/'data'
    experiment.prepare(SimpleNamespace(data_dir=d,fit_size=40000,selector_size=2000,dev_size=2000))
    fit,val,dev=(r.load_rows(d,k) for k in ('fit','selector_val','dev'))
    assert r.rows_digest(fit)==g.v.LOCK['inputs']['fit']
    assert r.rows_digest(val)==g.v.LOCK['inputs']['selector']
    h=g.reserve(raw)
    assert g.signature(h)==g.RESERVE
    r.validate_splits(fit+val+dev,h)
    assert len(h)==len({g.group(x['premise']) for x in h})==3000
    print('Verified V2 fit and selector hashes, 0 shared normalized premises or IDs with 44,000 rows, 3000 unique reserve',g.signature(h))

