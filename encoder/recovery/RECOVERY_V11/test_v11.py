"""Offline logic tests, no GPU/weights. Synthetic exporter does not write a ZIP to disk."""
import unittest,sys,json,io,zipfile,hashlib,contextlib
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import design as d
import analyze,run
class Tests(unittest.TestCase):
    def test_groups(self):
        y=[0,1,2,0,1,1]*16
        a=[1,1,0,1,0,2]*16
        e=[0,1,0,1,2,1]*16
        f=[0,1,2,0,1,1]*16
        r,k,p,meta=d.masks(y,f,e,a,12042)
        self.assertEqual(sum(r),32);self.assertEqual(sum(k),16)
        counts=lambda m:Counter((u,v) for u,v,g in zip(y,a,m) if g)
        self.assertEqual(counts(r),counts(p));self.assertNotEqual(r,p)
        self.assertEqual(d.masks(y,f,e,a,12042),(r,k,p,meta))
        self.assertTrue(all(not i*j for i,j in zip(p,k)))
        with self.assertRaises(ValueError):d.masks(y,[],e,a,12042)
    def test_ci(self):
        self.assertEqual(analyze.interval([-3]*23,3,100),[-100]*3)
        lo=analyze.interval([1,-1]*23,1,200)
        self.assertLess(lo[1],0);self.assertGreater(lo[2],0)
    def test_signed(self):
        self.assertEqual(len(set(d.ARMS)),10)
        self.assertIn(('repair_guard','permuted_guard'),d.contrast_rows())
        self.assertEqual(run.LOCK['plan']['seeds'],list(d.SEEDS))
        self.assertEqual(len(run.LOCK['original']),12)
        for k in run.CODE:
            if k.endswith('.py'):compile((run.H/k).read_bytes(),k,'exec')
    def test_swap(self):
        y=[0,0,0,1,1,1,2];a=[1,1,2,0,0,1,0];R=[1,1,1,1,1,0,1]
        order=d.target_swap(y,a,R,12042)
        self.assertEqual(order,[1,0,2,4,3,5,6])
        self.assertTrue(all((y[i],a[i])==(y[j],a[j]) for i,j in enumerate(order)))
    def test_exchange(self):
        # Full schema in memory, artificial IDs, no real training.
        seed=d.SEEDS[0];out=io.BytesIO();n=3000
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('manifest.json',json.dumps(dict(seeds=[seed],official_test=False,code={},slice_sha='fake')))
            z.writestr('code/inputs.json','{"slice_sha":"fake"}')
            z.writestr('rows.csv',run.csvstr([dict(id=i,label=i%3) for i in range(n)]))
            z.writestr(f'groups_{seed}.json','{"rescue":12,"protect":111}')
            fields=[];metrics=[]
            for arm in list(d.ARMS)+['start6','start8','start_ce','F']:
                steps=[1250,1500,1750,2000] if arm in d.ARMS else [0 if arm=='F' else 1000]
                if arm in d.ARMS:
                    z.writestr(f'{arm}_{seed}/history.json',json.dumps([dict(step=i,loss=1.,draw_sha='fake') for i in range(1001,2001)]))
                for t in steps:
                    fields.append(arm if t in [0,1000,2000] else arm+'_'+str(t))
                    metrics.append(dict(seed=seed,step=t,arm=arm,accuracy=100,fixed=0,broken=0,lost_F=0,R_saved=0))
            z.writestr('summary.csv',run.csvstr(metrics))
            z.writestr(f'pred_{seed}.csv',run.csvstr([dict.fromkeys(fields,i%3) for i in range(n)]))
        with contextlib.redirect_stdout(io.StringIO()):
            result=analyze.analyze(out)
        self.assertTrue(all(r['mean_pp']==0 for r in result))
if __name__=='__main__':unittest.main()
