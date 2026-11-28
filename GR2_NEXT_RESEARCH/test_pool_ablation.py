import unittest
import torch
from train_pool_ablation import make_panel

class PoolTests(unittest.TestCase):
    def test_matched_budgets_and_multiple_positives(self):
        dense=torch.arange(50,dtype=torch.float32).repeat(2,1)
        lexical=-dense
        gold=[[0,49],[25]]
        for hybrid in (False,True):
            panel=make_panel(dense,lexical,gold,hybrid)
            for i,g in enumerate(gold):
                row=panel.ids[i,panel.valid[i]].tolist()
                self.assertEqual(len(row),32+len(g))
                self.assertEqual(len(row),len(set(row)))
                self.assertEqual(set(panel.ids[i,panel.gold[i]].tolist()),set(g))
                self.assertFalse(set(panel.ids[i,panel.valid[i]&~panel.gold[i]].tolist())&set(g))

    def test_hybrid_changes_mining_without_changing_positive_labels(self):
        dense=torch.arange(50,dtype=torch.float32)[None,:]
        lexical=-dense
        d=make_panel(dense,lexical,[[25]],False)
        h=make_panel(dense,lexical,[[25]],True)
        self.assertEqual(int(d.valid.sum()),int(h.valid.sum()))
        self.assertNotEqual(set(d.ids[d.valid].tolist()),set(h.ids[h.valid].tolist()))
        self.assertTrue(torch.equal(d.gold,h.gold))

if __name__=='__main__': unittest.main()
