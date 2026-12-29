import unittest
import numpy as np
import torch

from butterfly.twins import (
    checkpoint_steps_for,
    compute_metrics,
    distance_offsets,
    relative_distance,
)


class TestMetrics(unittest.TestCase):
    def test_hand_made_counts(self):
        y_test = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
        base_preds = np.array([0, 0, 2, 9, 4, 1], dtype=np.int64)
        twin_preds = np.array([0, 1, 7, 8, 4, 1], dtype=np.int64)
        base_probs = np.array([0.95, 0.40, 0.80, 0.92, 0.99, 0.60], dtype=np.float32)
        twin_probs = np.array([0.90, 0.70, 0.60, 0.82, 0.99, 0.50], dtype=np.float32)

        m = compute_metrics(
            base_preds,
            base_probs,
            twin_preds,
            twin_probs,
            y_test,
            rel_weight_dist_end=0.125,
            weight_dist_end=0.5,
            base_move_end=4.0,
            rel_weight_dist_curve=[],
            bit_identical=False,
        )

        # idx 1: wrong->right (fixed), prob 0.40 (<0.5 and <0.9)
        # idx 2: right->wrong (broken), prob 0.80 (>=0.5 and <0.9)
        # idx 3: wrong->wrong (changed, neither fixed nor broken), prob 0.92 (>=0.9)
        self.assertEqual(m["n_changed"], 3)
        self.assertEqual(m["n_test"], 6)
        self.assertAlmostEqual(m["base_acc"], 3 / 6)
        self.assertAlmostEqual(m["twin_acc"], 3 / 6)
        self.assertEqual(m["n_fixed"], 1)
        self.assertEqual(m["n_broken"], 1)
        self.assertAlmostEqual(m["changed_unsure_05"], 1 / 3)
        self.assertAlmostEqual(m["changed_unsure_09"], 2 / 3)
        expected_prob_diff = np.mean([0.05, 0.30, 0.20, 0.10, 0.00, 0.10])
        self.assertAlmostEqual(m["mean_abs_top_prob_diff"], expected_prob_diff, places=6)
        self.assertEqual(m["changed_answers"], [[1, 0, 1], [2, 2, 7], [3, 9, 8]])

    def test_zero_changes(self):
        y_test = np.array([0, 1, 2], dtype=np.int64)
        preds = np.array([0, 1, 0], dtype=np.int64)
        probs = np.array([0.9, 0.8, 0.4], dtype=np.float32)
        m = compute_metrics(preds, probs, preds, probs, y_test, 0.0, 0.0, 1.0, [], True)
        self.assertEqual(m["n_changed"], 0)
        self.assertEqual(m["n_fixed"], 0)
        self.assertEqual(m["n_broken"], 0)
        self.assertEqual(m["changed_unsure_05"], 0.0)
        self.assertEqual(m["changed_unsure_09"], 0.0)
        self.assertEqual(m["mean_abs_top_prob_diff"], 0.0)
        self.assertEqual(m["changed_answers"], [])
        self.assertTrue(m["bit_identical"])

    def test_distance_offsets_and_checkpoints(self):
        self.assertEqual(distance_offsets(10), [1, 2, 5, 10])
        self.assertEqual(distance_offsets(2000), [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])
        self.assertEqual(checkpoint_steps_for(5, 15), [6, 7, 10, 15])

    def test_relative_distance(self):
        w0 = torch.tensor([0.0, 0.0])
        wb = torch.tensor([3.0, 4.0])
        wt = torch.tensor([3.0, 5.0])
        rel, dist, move = relative_distance(wt, wb, w0)
        self.assertAlmostEqual(dist, 1.0)
        self.assertAlmostEqual(move, 5.0)
        self.assertAlmostEqual(rel, 0.2)

        rel0, dist0, move0 = relative_distance(w0, w0, w0)
        self.assertEqual((rel0, dist0, move0), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
