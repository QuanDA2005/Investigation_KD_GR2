import unittest
import numpy as np
import torch
from study_core import candidate_masks, validate_splits, prediction_report, recovery_loss, choose_candidate


class StudyContracts(unittest.TestCase):
    def test_masks_are_real_subsets_with_baselines(self):
        masks = candidate_masks(12, 8)
        self.assertEqual(masks['suffix'], list(range(8)))
        self.assertEqual(len(set(tuple(v) for v in masks.values())), len(masks))
        self.assertTrue(all(len(v) == 8 and v == sorted(set(v)) for v in masks.values()))

    def test_premise_overlap_is_rejected_even_with_different_ids(self):
        fit = [dict(id='a', premise=' Same  sentence ', label=0)]
        val = [dict(id='b', premise='same sentence', label=1)]
        with self.assertRaises(ValueError):
            validate_splits(fit, val)

    def test_prediction_accounting_aligns_ids_and_counts_both_directions(self):
        base = [dict(id=str(i), label=y, prediction=p, premise_group=str(i), tokens=20, genre='x')
                for i, (y, p) in enumerate([(0, 0), (1, 1), (2, 0), (0, 1)])]
        student = [dict(r, prediction=p) for r, p in zip(base, [0, 2, 2, 0])]
        result = prediction_report(base, list(reversed(student)), min_group=1)
        self.assertEqual(result['lost_original_correct'], 1)
        self.assertEqual(result['fixed_original_wrong'], 2)
        self.assertAlmostEqual(result['accuracy_delta'], .25)
        self.assertAlmostEqual(result['lost_original_correct_rate'], .5)
        with self.assertRaises(ValueError):
            prediction_report(base, student[:-1])

    def test_teacher_errors_are_excluded_from_retention_and_teacher_has_no_gradient(self):
        student = torch.tensor([[1., 0., 0.], [0., 0., 1.]], requires_grad=True)
        teacher = torch.tensor([[4., 0., 0.], [0., 4., 0.]], requires_grad=True)
        labels = torch.tensor([0, 2])
        ce, retain = recovery_loss(student, teacher, labels, torch.ones(2), 'retain', .5, 2)
        baseline, _ = recovery_loss(student, teacher, labels, torch.ones(2), 'ce', .5, 2)
        expected = torch.nn.functional.kl_div(torch.log_softmax(student[0] / 2, -1),
                    torch.softmax(teacher[0].detach() / 2, -1), reduction='sum') * 4 / 2
        self.assertAlmostEqual(float((ce - baseline).detach()), float(.5 * expected.detach()), places=6)
        ce.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(float(student.grad.norm()), 0)

    def test_group_selection_requires_accuracy_floor_and_ignores_tiny_groups(self):
        records = [dict(name='a', accuracy=.83, worst_retention=.75),
                   dict(name='b', accuracy=.82, worst_retention=.90),
                   dict(name='c', accuracy=.78, worst_retention=.99)]
        self.assertEqual(choose_candidate(records, .81, 'retention')['name'], 'b')
        self.assertEqual(choose_candidate(records, .81, 'accuracy')['name'], 'a')
        self.assertIsNone(choose_candidate(records, .99, 'retention'))

    def test_label_mismatch_and_duplicate_predictions_rejected(self):
        row = dict(id='x', label=0, prediction=0, premise_group='x', tokens=10, genre='x')
        with self.assertRaises(ValueError):
            prediction_report([row], [dict(row, label=1)])
        with self.assertRaises(ValueError):
            prediction_report([row, row], [row, row])


if __name__ == '__main__':
    unittest.main()
