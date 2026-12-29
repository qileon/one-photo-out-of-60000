import unittest
import numpy as np
import torch

from butterfly.data import Dataset, first_used_step, make_batches, pick_picture_indices
from butterfly.net import flat_weights, make_model, perturb_one_weight_ulp, setup_determinism
from butterfly.twins import (
    CONDITIONS,
    checkpoint_steps_for,
    plan_perturbation,
    run_pair,
    run_twin,
    train_base,
)


def make_synthetic_dataset(n_train=256, n_test=64, seed=123, device="cpu"):
    rng = np.random.default_rng(seed)
    x_train_u8 = rng.integers(0, 256, size=(n_train, 1, 28, 28), dtype=np.uint8)
    y_train_np = rng.integers(0, 10, size=(n_train,), dtype=np.int64)
    x_test_u8 = rng.integers(0, 256, size=(n_test, 1, 28, 28), dtype=np.uint8)
    y_test_np = rng.integers(0, 10, size=(n_test,), dtype=np.int64)
    dev = torch.device(device)
    return Dataset(
        name="mnist",
        x_train_u8=x_train_u8,
        y_train_np=y_train_np,
        x_train=torch.from_numpy(x_train_u8.astype(np.float32) / 255.0).to(dev),
        y_train=torch.from_numpy(y_train_np).to(dev),
        x_test=torch.from_numpy(x_test_u8.astype(np.float32) / 255.0).to(dev),
        y_test=torch.from_numpy(y_test_np).to(dev),
        y_test_np=y_test_np,
    )


class TestConditions(unittest.TestCase):
    def setUp(self):
        setup_determinism()

    def test_same_bit_identical_cpu(self):
        ds = make_synthetic_dataset(device="cpu")
        _, res = run_pair(ds, "same", seed=0, picture_slot=0, steps=10, batch_size=32, device="cpu")
        self.assertTrue(res["bit_identical"])
        self.assertEqual(res["n_changed"], 0)
        self.assertEqual(res["rel_weight_dist_end"], 0.0)
        for pt in res["rel_weight_dist_curve"]:
            self.assertEqual(pt["rel_dist"], 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_same_bit_identical_cuda(self):
        ds = make_synthetic_dataset(device="cuda")
        _, res = run_pair(ds, "same", seed=1, picture_slot=0, steps=10, batch_size=32, device="cuda")
        self.assertTrue(res["bit_identical"])
        self.assertEqual(res["n_changed"], 0)
        self.assertEqual(res["rel_weight_dist_end"], 0.0)
        for pt in res["rel_weight_dist_curve"]:
            self.assertEqual(pt["rel_dist"], 0.0)

    def test_picture_is_used_and_shared_across_conditions(self):
        ds = make_synthetic_dataset(n_train=500, device="cpu")
        batches = make_batches(len(ds.y_train_np), batch_size=32, steps=5, seed=7)
        pics_1 = pick_picture_indices(batches, 1, seed=7)
        pics_3 = pick_picture_indices(batches, 3, seed=7)
        self.assertEqual(pics_1[0], pics_3[0])

        pic_idx = pics_3[2]
        step0 = first_used_step(batches, pic_idx)
        self.assertTrue(0 <= step0 < 5)
        self.assertTrue(np.any(batches[step0] == pic_idx))
        if step0 > 0:
            self.assertFalse(np.any(batches[:step0] == pic_idx))

        planned = [
            plan_perturbation(c, 7, 2, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
            for c in CONDITIONS
        ]
        for info in planned:
            self.assertEqual(info["picture_idx"], pic_idx)
            self.assertEqual(info["first_used_step"], step0 + 1)

    def test_remove_changes_only_one_image_and_label(self):
        ds = make_synthetic_dataset(device="cpu")
        batches = make_batches(len(ds.y_train_np), 32, 10, seed=2)
        pic_idx = pick_picture_indices(batches, 1, seed=2)[0]
        info = plan_perturbation("remove", 2, 0, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
        donor = info["donor_idx"]
        self.assertNotEqual(donor, pic_idx)

        x_copy = ds.x_train.clone()
        y_copy = ds.y_train.clone()
        x_copy[pic_idx] = x_copy[donor]
        y_copy[pic_idx] = y_copy[donor]

        diff_img = torch.nonzero((x_copy != ds.x_train).any(dim=(1, 2, 3))).view(-1).tolist()
        self.assertEqual(diff_img, [pic_idx])
        self.assertTrue(torch.equal(x_copy[pic_idx], ds.x_train[donor]))
        self.assertEqual(int(y_copy[pic_idx].item()), int(ds.y_train[donor].item()))

    def test_label_changes_only_one_label(self):
        ds = make_synthetic_dataset(device="cpu")
        batches = make_batches(len(ds.y_train_np), 32, 10, seed=3)
        pic_idx = pick_picture_indices(batches, 1, seed=3)[0]
        info = plan_perturbation("label", 3, 0, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
        self.assertEqual(info["old_label"], int(ds.y_train_np[pic_idx]))
        self.assertNotEqual(info["new_label"], info["old_label"])
        self.assertTrue(0 <= info["new_label"] < 10)

    def test_pixel_changes_exactly_one_pixel_by_one_step(self):
        ds = make_synthetic_dataset(device="cpu")
        batches = make_batches(len(ds.y_train_np), 32, 10, seed=4)
        pic_idx = pick_picture_indices(batches, 1, seed=4)[0]
        info = plan_perturbation("pixel", 4, 0, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
        self.assertEqual(abs(info["new_val"] - info["old_val"]), 1)
        self.assertTrue(0 <= info["new_val"] <= 255)

        x_copy = ds.x_train.clone()
        x_copy[pic_idx, 0, info["row"], info["col"]] = info["new_val"] / 255.0
        diff_mask = x_copy != ds.x_train
        self.assertEqual(int(diff_mask.sum().item()), 1)
        self.assertTrue(bool(diff_mask[pic_idx, 0, info["row"], info["col"]].item()))

    def test_order_swaps_first_batch_and_later_batch(self):
        ds = make_synthetic_dataset(device="cpu")
        batches = make_batches(len(ds.y_train_np), 32, 10, seed=5)

        # Case 1: picture first appears in batch 0
        pic_in_first = int(batches[0, 3])
        # Case 2: picture first appears in a later batch
        in_first = set(batches[0].tolist())
        pic_later = next(int(x) for x in batches[2] if int(x) not in in_first)

        for pic_idx in (pic_in_first, pic_later):
            info = plan_perturbation("order", 5, 0, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
            self.assertEqual(info["enter_step"], 0)
            self.assertGreater(info["swap_later_batch"], 0)
            twin_batches = batches.copy()
            p0 = info["swap_first_pos"]
            lb = info["swap_later_batch"]
            pl = info["swap_later_pos"]
            twin_batches[0, p0], twin_batches[lb, pl] = twin_batches[lb, pl], twin_batches[0, p0]

            diffs = np.argwhere(twin_batches != batches)
            self.assertEqual(len(diffs), 2)
            self.assertEqual({tuple(diffs[0]), tuple(diffs[1])}, {(0, p0), (lb, pl)})
            self.assertEqual(twin_batches[0, p0], batches[lb, pl])
            self.assertEqual(twin_batches[lb, pl], batches[0, p0])

    def test_bit_changes_exactly_one_weight_by_one_ulp(self):
        m_base = make_model(seed=6, device="cpu")
        m_twin = make_model(seed=6, device="cpu")
        w_base = flat_weights(m_base)
        old_w, new_w = perturb_one_weight_ulp(m_twin, 12345)
        w_twin = flat_weights(m_twin)

        diff_idx = torch.nonzero(w_base != w_twin).view(-1).tolist()
        self.assertEqual(diff_idx, [12345])
        expected = float(np.nextafter(np.float32(old_w), np.float32(np.inf)))
        self.assertEqual(new_w, expected)
        self.assertEqual(float(w_twin[12345].item()), expected)

    def test_seed_changes_init_and_batches(self):
        ds = make_synthetic_dataset(device="cpu")
        batches = make_batches(len(ds.y_train_np), 32, 10, seed=8)
        pic_idx = pick_picture_indices(batches, 1, seed=8)[0]
        info = plan_perturbation("seed", 8, 0, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
        self.assertNotEqual(info["twin_seed"], 8)
        twin_batches = make_batches(len(ds.y_train_np), 32, 10, seed=info["twin_seed"])
        self.assertFalse(np.array_equal(batches, twin_batches))
        w1 = flat_weights(make_model(8, device="cpu"))
        w2 = flat_weights(make_model(info["twin_seed"], device="cpu"))
        self.assertFalse(torch.equal(w1, w2))

    def test_all_conditions_run_and_restore_dataset(self):
        ds = make_synthetic_dataset(device="cpu")
        x_orig = ds.x_train.clone()
        y_orig = ds.y_train.clone()
        batches = make_batches(len(ds.y_train_np), 32, 10, seed=9)
        pic_idx = pick_picture_indices(batches, 1, seed=9)[0]

        ckpts = set()
        for cond in CONDITIONS:
            info = plan_perturbation(cond, 9, 0, pic_idx, batches, ds.x_train_u8, ds.y_train_np)
            ckpts.update(checkpoint_steps_for(info["enter_step"], 10))

        base_run = train_base(ds, seed=9, steps=10, checkpoint_steps=ckpts, batch_size=32, device="cpu")
        for cond in CONDITIONS:
            res = run_twin(base_run, ds, cond, 0, pic_idx, device="cpu")
            self.assertTrue(torch.equal(ds.x_train, x_orig))
            self.assertTrue(torch.equal(ds.y_train, y_orig))
            if cond == "same":
                self.assertTrue(res["bit_identical"])
                self.assertEqual(res["rel_weight_dist_end"], 0.0)
            else:
                self.assertFalse(res["bit_identical"])
                self.assertGreater(res["rel_weight_dist_end"], 0.0)
                self.assertGreater(len(res["rel_weight_dist_curve"]), 0)


if __name__ == "__main__":
    unittest.main()
