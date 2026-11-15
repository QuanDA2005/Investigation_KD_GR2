import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gr2_data import extract_scifact, load_data, load_vectors, save_vectors
from gr2_projection import (Config, boundary_masks, candidates, centered_mse, evaluate,
                            fit_pca, margin, run_width, seed_list)
from run_experiment import main as experiment
import zipfile
import json


def make_data(root, make_test=True):
    directory = root / "scifact"
    (directory / "qrels").mkdir(parents=True)
    docs = [{"_id": str(i), "title": "T", "text": f"paper {i}"} for i in range(25)]
    qs = [{"_id": str(i), "text": f"claim {i}"} for i in range(25)]
    for name, rows in [("corpus", docs), ("queries", qs)]:
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    header = "query-id\tcorpus-id\tscore\n"
    (directory / "qrels/train.tsv").write_text(
        header + "".join(f"{i}\t{i}\t1\n" for i in range(24)), encoding="utf-8")
    if make_test:
        (directory / "qrels/test.tsv").write_text(header + "24\t24\t1\n", encoding="utf-8")
    return directory


class DataTests(unittest.TestCase):
    def test_dev_does_not_open_test_and_fit_is_stable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = make_data(Path(temp), make_test=False)
            data = load_data(path, "dev")
            self.assertEqual(len(data.fit_ids) + len(data.eval_ids), 24)
            self.assertTrue(set(data.fit_ids).isdisjoint(data.eval_ids))
            self.assertNotIn("24", data.fit_ids + data.eval_ids)
            with self.assertRaises(FileNotFoundError):
                load_data(path, "test")

    def test_cache_checks_ids_and_content_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = make_data(Path(temp))
            data = load_data(path, "dev")
            rng = np.random.default_rng(1)
            output = Path(temp) / "vectors.npz"
            vectors = rng.normal(size=(25, 8))
            save_vectors(output, data, vectors, vectors, {"model": "fixture"})
            self.assertEqual(tuple(load_vectors(output, data)[0].shape), (25, 8))
            with (path / "queries.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_vectors(output, load_data(path, "dev"))

    def test_extract_only_unique_scifact_entries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = make_data(root)
            archive = root / "fixture.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                for file in directory.rglob("*"):
                    if file.is_file():
                        handle.write(file, "old/data/scifact/" + file.relative_to(directory).as_posix())
                handle.writestr("../unrelated.txt", "skip")
            out = root / "copy"
            extract_scifact(archive, out)
            self.assertEqual(load_data(directory, "dev").fingerprint, load_data(out, "dev").fingerprint)
            self.assertFalse((root / "unrelated.txt").exists())

    def test_test_split_rejects_overlap_with_dev_even_when_not_in_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            path = make_data(Path(temp))
            qid = load_data(path, "dev").eval_ids[0]
            (path / "qrels/test.tsv").write_text(f"query-id\tcorpus-id\tscore\n{qid}\t1\t1\n")
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_data(path, "test")

    def test_dev_excludes_unassigned_text_duplicates_without_test_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = make_data(Path(temp), make_test=False)
            qid = load_data(path, "dev").eval_ids[0]
            text_path = path / "queries.jsonl"
            rows = [json.loads(line) for line in text_path.read_text(encoding="utf-8").splitlines()]
            rows[24]["text"] = f"  CLAIM   {qid}  "
            text_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            data = load_data(path, "dev")
            self.assertNotIn(qid, data.eval_ids)
            self.assertIn(qid, data.excluded["dev_text_duplicate"])


class ProjectionTests(unittest.TestCase):
    def test_fit_candidates_preserve_boundary_and_include_all_gold(self):
        scores = torch.tensor([[3., 2., 1., 0.], [0., 1., 2., 3.]])
        panel = candidates(scores, [[1, 3], [3]], 2)
        self.assertEqual(panel.ids.tolist(), [[0, 1, 3], [3, 2, 0]])
        self.assertEqual(panel.gold.tolist(), [[False, True, True], [True, False, False]])
        self.assertEqual(panel.valid.tolist(), [[True, True, True], [True, True, False]])

    def test_matched_masks_equal_count_and_exclude_teacher_ties(self):
        ref = torch.tensor([[0.6, 0.5, 0.4, 0.4], [0.3, 0.2, 0.2, 0.1]])
        pca = torch.tensor([[0.3, 0.5, 0.4, 0.6], [0.3, 0.2, 0.2, 0.1]])
        eligible, flip, rank, shuffled = boundary_masks(ref, pca, 2, 2, 9)
        self.assertEqual(flip.sum(dim=1).tolist(), [3, 0])
        self.assertTrue(torch.equal(flip.sum(1), rank.sum(1)))
        self.assertTrue(torch.equal(flip.sum(1), shuffled.sum(1)))
        self.assertFalse(eligible[1, 2].item())
        self.assertFalse((rank & ~eligible).any())
        self.assertTrue(torch.equal(shuffled, boundary_masks(ref, pca, 2, 2, 9)[3]))

    def test_centered_loss_matches_all_ordered_pairs_and_gradient(self):
        student = torch.tensor([[1., 4., 2., 80.]], requires_grad=True)
        teacher = torch.tensor([[2., 3., 1., -10.]])
        valid = torch.tensor([[True, True, True, False]])
        loss = centered_mse(student, teacher, valid)
        residual = (student - teacher)[0, :3]
        torch.testing.assert_close(loss, (residual[:, None] - residual).square().mean() / 2)
        loss.backward()
        self.assertGreater(float(student.grad[0, :3].norm()), 0)
        self.assertEqual(float(student.grad[0, 3]), 0.)

    def test_eval_separates_membership_and_gold(self):
        result = evaluate(torch.tensor([[.9, .8, .4, .2]]),
                          torch.tensor([[.9, .4, .8, .2]]), [[1]], 2, 1)[0]
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["fidelity"], .5)
        self.assertEqual(result["boundary_wrong"], 1)
        self.assertEqual(result["lost_gold"], [])
        self.assertEqual(result["new_gold"], [1])

    def test_end_to_end_all_arms_with_multiple_positives(self):
        torch.set_num_threads(2)
        rng = torch.Generator().manual_seed(19)
        docs = torch.nn.functional.normalize(torch.randn(25, 8, generator=rng))
        queries = torch.nn.functional.normalize(torch.randn(9, 8, generator=rng))
        config = Config(k=3, radius=2, top=8, epochs=1, batch=3)
        run = run_width(docs, queries[:6], queries[6:], [[0, 2], [1], [5], [8], [21], [24]],
                        [[2], [3, 4], [8]], width=4, seed=42, config=config,
                        external=(queries[:6] @ docs.T, queries[6:] @ docs.T))
        self.assertEqual(set(run["records"]), {"full", "truncate", "random", "pca", "svd_margin",
                         "sft", "score_kl", "center", "pos_margin", "boundary", "rank",
                         "shuffle", "flip", "relevance_rank", "relevance_residual", "relevance_flip",
                         "mpnet", "mpnet_center"})
        self.assertEqual(tuple(run["weights"]["flip"].shape), (8, 4))
        self.assertEqual(len(run["records"]["flip"]), 3)
        self.assertEqual(run["panel"]["fit_queries"], 6)
        self.assertTrue(np.isfinite(run["train"]["flip"]["last"]["loss"]))

    def test_pca_is_orthogonal_and_widths_are_nested(self):
        docs = torch.rand(21, 7, generator=torch.Generator().manual_seed(3))
        center, components = fit_pca(docs)
        torch.testing.assert_close(components.T @ components, torch.eye(7))
        torch.testing.assert_close(center, docs.mean(0))
        self.assertEqual(margin(torch.zeros(2, 6), 3, 2).shape, (2, 4))

    def test_seed_list_rejects_duplicates(self):
        self.assertEqual(seed_list("42,7"), [42, 7])
        with self.assertRaises(ValueError):
            seed_list("42,42")

    def test_cli_exports_weights_and_enforces_dev_lock_before_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_path = make_data(root)
            data = load_data(data_path, "dev")
            cache = root / "cache.npz"
            rng = np.random.default_rng(3)
            save_vectors(cache, data, rng.normal(size=(25, 8)), rng.normal(size=(25, 8)),
                         {"kind": "dense", "model": "test fixture"})
            base = ["run_experiment.py", "--data", str(data_path), "--cache", str(cache),
                    "--widths", "4", "--seeds", "7", "--epochs", "1", "--k", "3",
                    "--radius", "1", "--top", "8", "--benchmark", "0", "--threads", "2"]
            dev_out = root / "dev"
            with patch("sys.argv", base + ["--out", str(dev_out)]):
                experiment()
            with np.load(dev_out / "w4/seed_7/projection_weights.npz") as weights:
                self.assertEqual(weights["input_mean"].shape, (8,))
                self.assertEqual(weights["center"].shape, (8, 4))
            test_args = base + ["--out", str(root / "test"), "--stage", "test",
                                "--lock", str(dev_out / "manifest.json")]
            with patch("sys.argv", test_args + ["--epochs", "2"]):
                with self.assertRaisesRegex(ValueError, "locked"):
                    experiment()
            with patch("sys.argv", test_args):
                experiment()
            final = json.loads((root / "test/manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(final["data_sizes"]["eval"], 1)
            self.assertIsNotNone(final["test_qrels_sha256"])


if __name__ == "__main__":
    unittest.main()

