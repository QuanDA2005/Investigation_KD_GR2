import unittest
from pair_core import *
from probe_v9 import summary
class Check(unittest.TestCase):
 def test_cancel(self):
  self.assertAlmostEqual(interaction([2+9,5+3,2+3,5+9]),0)
 def test_swap(self):
  self.assertEqual(interaction([3,2,1,0]),-interaction([1,0,3,2]))
 def test_match(self):
  rows=[dict(id=str(i),label=i//4,hypothesis='no '+str(i),premise='a '+str(i),genre='a') for i in range(8)]
  self.assertEqual(match(rows),match(rows));self.assertEqual(len(match(rows)),4)
  self.assertTrue(all(i//4==j//4 for i,j,_ in match(rows)))
  self.assertEqual(len({i for p in match(rows) for i in p[:2]}),8)
 def test_score(self):
  self.assertEqual(score([3.,4.,6.]),-2.)
  self.assertEqual(score([4.,5.,7.]),-2.)
 def test_neg(self):
  self.assertEqual(cue("I don't like it."),1);self.assertEqual(cue('nobody here'),1);self.assertEqual(cue('odd'),0)
 def test_guard(self):
  self.assertEqual(band(3,2),2);self.assertEqual(band(-1,2),0)
  self.assertEqual(penalty(0,-1),0);self.assertEqual(penalty(1,2),0);self.assertEqual(penalty(1,-1),1.5)
 def test_aggregate(self):
  x=summary([dict(label=0,cue=0,shift=.19,F=1,S=0)],['F','S'])
  self.assertEqual(len(x),4);self.assertEqual(x[-1]['mean_abs_gap_F'],1)
if __name__=='__main__':unittest.main()
