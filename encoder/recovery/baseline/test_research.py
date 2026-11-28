import unittest
import numpy as np
import torch

from research_core import canonical_order, group_split, gold_margin, js_divergence, select_subset, kd_loss, prune_layers


class ResearchContracts(unittest.TestCase):
    def test_label_permutation_is_semantic(self):
        self.assertEqual(canonical_order({0:'entailment',1:'neutral',2:'contradiction'}), [2,0,1])
        with self.assertRaises(ValueError): canonical_order({0:'LABEL_0',1:'LABEL_1',2:'LABEL_2'})

    def test_premise_variants_never_cross_splits(self):
        self.assertEqual(group_split(' A  person is walking. '), group_split('a person is walking.'))
        self.assertEqual(group_split('A person is walking.'), group_split('A person is walking.'))

    def test_unsigned_change_cannot_tell_damage_from_improvement(self):
        before=np.array([[3.,1.,0.],[1.,3.,0.]])
        after=before[::-1].copy();y=np.array([0,0])
        delta=gold_margin(before,y)-gold_margin(after,y)
        self.assertGreater(delta[0],0);self.assertLess(delta[1],0)
        np.testing.assert_allclose(js_divergence(before,after)[0],js_divergence(before,after)[1])

    def test_subset_matches_label_length_histogram_and_gate(self):
        y=np.repeat([0,1,2],8);length=np.tile([20,20,20,20,100,100,100,100],3)
        eligible=np.ones(24,bool);eligible[0]=False
        a=select_subset(np.arange(24),y,length,eligible,12,42)
        b=select_subset(-np.arange(24),y,length,eligible,12,42)
        self.assertNotIn(0,a);self.assertNotIn(0,b)
        self.assertEqual(len(a),12);self.assertEqual(len(set(a)),12)
        for label in [0,1,2]:
            for bucket in [False,True]:
                self.assertEqual(sum((y[a]==label)&((length[a]>64)==bucket)),sum((y[b]==label)&((length[b]>64)==bucket)))
        np.testing.assert_array_equal(a,select_subset(np.arange(24),y,length,eligible,12,42))

    def test_empty_teacher_gate_fails_instead_of_filling(self):
        with self.assertRaises(ValueError):select_subset(np.arange(3),np.arange(3),np.ones(3),np.zeros(3,bool),2,42)

    def test_kd_detaches_teacher_but_updates_student(self):
        s=torch.tensor([[.2,.5,-.1]],requires_grad=True);t=torch.tensor([[2.,-1.,0.]],requires_grad=True)
        loss=kd_loss(s,t,2.).sum();loss.backward()
        self.assertIsNone(t.grad);self.assertGreater(s.grad.norm().item(),0)

    def test_pruning_physically_removes_layers(self):
        from transformers import RobertaConfig,RobertaForSequenceClassification
        m=RobertaForSequenceClassification(RobertaConfig(vocab_size=30,hidden_size=12,num_attention_heads=3,num_hidden_layers=4,intermediate_size=24,num_labels=3))
        n=sum(p.numel() for p in m.parameters());prune_layers(m,2,'even')
        self.assertEqual(len(m.roberta.encoder.layer),2);self.assertEqual(m.config.num_hidden_layers,2)
        self.assertLess(sum(p.numel() for p in m.parameters()),n)
        out=m(input_ids=torch.tensor([[0,4,5,2]]),attention_mask=torch.ones(1,4,dtype=torch.long)).logits
        self.assertEqual(tuple(out.shape),(1,3))


if __name__=='__main__':unittest.main()
