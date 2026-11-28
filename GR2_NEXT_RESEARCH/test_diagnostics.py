"""Small correctness tests for the next-research diagnostics; no test labels."""
import builtins
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostic_suite as ds


class DiagnosticTests(unittest.TestCase):
    def test_doc_id_ties_ignore_input_order(self):
        ids = np.array(['20', '10', '3'])
        self.assertEqual(ds.stable_rank(np.ones(3), ids).tolist(), [1, 0, 2])
        order = np.array([2, 0, 1])
        actual = ds.stable_rank(np.ones(3), ids[order])
        self.assertEqual(ids[order][actual].tolist(), ['10', '20', '3'])

    def test_rrf_source_order_and_candidate_order(self):
        ranks = [np.array([1, 3, 2, 4]), np.array([4, 2, 3, 1])]
        ids = np.array(['a', 'b', 'c', 'd'])
        pool = np.array([3, 1, 0, 2])
        a = ds.rrf_rank(ranks, pool, ids)
        b = ds.rrf_rank(ranks[::-1], pool[::-1], ids)
        self.assertEqual(a.tolist(), b.tolist())
        self.assertEqual(a.tolist(), [0, 3, 1, 2])

    def test_quantization_reconstruction_and_zero(self):
        x = np.array([[1., -.5, 0.], [0., 0., 0.]], np.float32)
        packed, scale = ds.quantize(x, 'row')
        self.assertEqual(packed.dtype, np.int8)
        actual = ds.reconstruct(packed, scale)
        self.assertLessEqual(float(np.abs(actual-x).max()), 1/254 + 1e-7)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(actual[1], x[1])

    def test_byte_accounting_includes_scales_and_transform(self):
        packed, scale = ds.quantize(np.ones((5, 256), np.float32), 'row')
        payload = ds.payload_account(packed, scale, np.zeros(384, np.float32), np.zeros((384,256), np.float32))
        self.assertEqual(payload['index_bytes'], 5*260)
        self.assertEqual(payload['index_bytes_per_document'], 260)
        self.assertEqual(payload['transform_bytes'], (384+384*256)*4)
        packed, scale = ds.quantize(np.ones((5, 256), np.float32), 'global')
        self.assertEqual(ds.payload_account(packed, scale)['index_bytes'], 5*256+4)

    def test_query_and_doc_reconstruction_same_pipeline(self):
        x = np.array([[.1, -.8, .2], [.3, .4, .5]], np.float32)
        for mode in ('fp32', 'fp16', 'row', 'global'):
            arm = ds.make_arm('test', x, mode)
            np.testing.assert_allclose(arm['docs'], ds.query_transform(x, arm), atol=1e-7)

    def test_gold_eviction_is_relative_to_reference(self):
        row = ds.metrics(np.array([2, 1]), [0, 1], np.array([0, 2]), ['a', 'b', 'c'])
        self.assertEqual(row['lost_gold'], ['a'])
        self.assertEqual(row['new_gold'], ['b'])
        self.assertEqual(row['recall'], .5)

    def test_clean_split_without_opening_official_test_qrels(self):
        real_open = io.open
        opened = []
        def guarded_open(file, *args, **kwargs):
            name = str(file).replace('\\', '/').lower()
            self.assertFalse(name.endswith('/qrels/test.tsv'), name)
            opened.append(name)
            return real_open(file, *args, **kwargs)
        with patch('io.open', guarded_open), patch('builtins.open', guarded_open):
            data = ds.load_clean_data()
        self.assertEqual((len(data.fit_ids), len(data.eval_ids)), (640,165))
        self.assertFalse(set(data.fit_ids) & set(data.eval_ids))
        self.assertIsNone(data.test_hash)
        self.assertTrue(any(p.endswith('/qrels/train.tsv') for p in opened))

    def test_existing_output_is_rejected(self):
        with self.assertRaises(FileExistsError):
            ds.create_output(Path(__file__).resolve().parent)

    def test_official_test_guard_blocks_access(self):
        with self.assertRaises(PermissionError):
            ds.guard_official_test_access('open', ('./GR2_Runtime/scifact/qrels/test.tsv', 'r', 0))
        ds.guard_official_test_access('open', ('./GR2_Runtime/scifact/qrels/train.tsv', 'r', 0))


if __name__ == '__main__':
    unittest.main()
