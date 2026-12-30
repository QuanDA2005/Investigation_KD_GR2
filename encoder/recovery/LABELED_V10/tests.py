import unittest,collections,csv,io,re
import numpy as np
from design import make,verify,HERE,dump,digest
from measure import metrics,ridge,evaluate
from diagnose import report
rows=make()
class Test(unittest.TestCase):
    def test_data(self):
        self.assertTrue(verify(rows))
        self.assertEqual(dump(rows),(HERE/'grids.jsonl').read_bytes())
        self.assertEqual(digest(rows),'e9914262bdbffd555f91045bb969ed78ac6e38fc555b5d48b4d36be6b6d0c44c')
        self.assertEqual(collections.Counter(r['label'] for r in rows),{0:160,1:160,2:64})
    def test_word_rules(self):
        for r in rows:
            p,h=r['premise'],r['hypothesis']
            f=r['family'];neg=' not ' in h
            if f=='time':yes=re.search(r'\d+',p)[0]==re.search(r'\d+',h)[0]
            elif f=='state':yes=('unlocked' in h)==('unlocked' in p)
            elif f in ('role','order'):yes=p[:-1].split()[-1]==h.split()[0]
            else:
                if p.split()[0]!=h.split()[0]:
                    self.assertEqual(r['label'],2);continue
                yes=' not ' not in p
            self.assertEqual(r['label'],int(yes!=neg))
    def test_same_words(self):
        for i in range(0,384,4):
            if rows[i]['family'] in ('order','role'):
                for s in ('premise','hypothesis'):
                    self.assertEqual(len({tuple(sorted(re.findall('[a-z]+',r[s].lower()))) for r in rows[i:i+4]}),1)
    def test_splits(self):
        for f in set(r['family'] for r in rows):
            a=[r for r in rows if r['family']==f];b=[r for r in rows if r['family']!=f]
            self.assertEqual((len(a),len(b)),(64,320))
            for name in ('group','premise','hypothesis'):
                self.assertTrue(set(r[name] for r in a).isdisjoint(r[name] for r in b))
    def test_metrics(self):
        z=np.eye(3)[[r['label'] for r in rows]]
        m=metrics(z,rows)
        self.assertEqual((m['positive_direction_pct'],m['perfect']),(100.,96))
        self.assertEqual(metrics(z*0,rows)['perfect'],0)
        z[0]=0
        self.assertEqual(metrics(z,rows)['perfect'],95)
    def test_ridge(self):
        x=np.ones((6,2));y=np.array([0,0,0,1,1,2])
        np.testing.assert_allclose(ridge(x,x[:1],y),[[.5,1/3,1/6]])
    def test_permutation(self):
        from perm_control import controls
        x=np.tile(np.eye(3)[[r['label'] for r in rows]],(1,513))
        r=controls('known',x,reps=3)
        self.assertEqual([u['lofo'] for u in r],[100.,96.]*3)
    def test_pipeline(self):
        y=np.array([r['label'] for r in rows]);x=np.tile(np.eye(3)[y],(1,513))
        st,pr=evaluate('F',rows,x,(x[:96],y[:96]))
        self.assertEqual(len(pr),3840)
        self.assertEqual(len(st),270)
        names=['F','12_ce_s12042','8_kd_s12042','6_kd_s12042']
        z=report([dict(r,model=n) for n in names for r in pr],dict.fromkeys(names,1))
        a=next(csv.DictReader(io.StringIO(z['paired.csv'])))
        self.assertEqual((a['both'],a['win6']),('96','0'))
        g=list(csv.DictReader(io.StringIO(z['native_groups.csv'])))
        self.assertEqual(float(g[0]['C_aligned_I']),1.5)
        self.assertEqual(sum(not r['C_aligned_I'] for r in g),64)
if __name__=='__main__':unittest.main(verbosity=2)
