import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np

from butterfly.data import load_dataset
import run_all


def write_synthetic_npz(folder, name="mnist", n_train=256, n_test=64):
    rng = np.random.default_rng(42)
    np.savez(
        Path(folder) / f"{name}.npz",
        x_train=rng.integers(0, 256, size=(n_train, 28, 28), dtype=np.uint8),
        y_train=rng.integers(0, 10, size=(n_train,), dtype=np.int64),
        x_test=rng.integers(0, 256, size=(n_test, 28, 28), dtype=np.uint8),
        y_test=rng.integers(0, 10, size=(n_test,), dtype=np.int64),
    )


class TestResumeAndRunner(unittest.TestCase):
    def test_photo_data_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_synthetic_npz(tmp, "mnist", n_train=64, n_test=16)
            with mock.patch.dict(os.environ, {"PHOTO_DATA": tmp}):
                ds = load_dataset("mnist", device="cpu")
            self.assertEqual(ds.x_train.shape, (64, 1, 28, 28))
            self.assertEqual(ds.x_test.shape, (16, 1, 28, 28))

    def test_build_jobs_once_per_base_for_same_and_seed(self):
        jobs = run_all.build_jobs(
            datasets=["mnist"],
            conditions=["same", "remove", "seed"],
            seeds=[0, 1],
            pictures=[0, 1, 2],
            steps_list=[2000],
        )
        self.assertEqual(
            jobs[("mnist", 2000, 0)],
            [("same", 0), ("remove", 0), ("remove", 1), ("remove", 2), ("seed", 0)],
        )

    def test_resume_skips_finished_runs_and_trains_base_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "results"
            data_dir.mkdir()
            write_synthetic_npz(data_dir, "mnist", n_train=256, n_test=64)

            jobs = run_all.build_jobs(
                datasets=["mnist"],
                conditions=["same", "remove"],
                seeds=[0],
                pictures=[0, 1],
                steps_list=[10],
            )
            buf = io.StringIO()
            with mock.patch("run_all.train_base", wraps=run_all.train_base) as mocked_base:
                completed = run_all.execute_jobs(
                    jobs,
                    out_dir=out_dir,
                    device="cpu",
                    batch_size=32,
                    data_dir=data_dir,
                    stream=buf,
                )
                self.assertEqual(mocked_base.call_count, 1)

            self.assertEqual(len(completed), 3)
            lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 3)

            same_path = run_all.result_path(out_dir, "mnist", "same", 0, 0, 10)
            self.assertTrue(same_path.exists())
            with open(same_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["bit_identical"])
            self.assertEqual(data["n_changed"], 0)

            # Mark one file with sentinel content and re-run: all 3 should be skipped
            sentinel = {"sentinel": True}
            run_all.write_json_atomic(same_path, sentinel)

            buf2 = io.StringIO()
            with mock.patch("run_all.train_base", wraps=run_all.train_base) as mocked_base2:
                completed2 = run_all.execute_jobs(
                    jobs,
                    out_dir=out_dir,
                    device="cpu",
                    batch_size=32,
                    data_dir=data_dir,
                    stream=buf2,
                )
                self.assertEqual(mocked_base2.call_count, 0)

            self.assertEqual(completed2, [])
            self.assertEqual(buf2.getvalue(), "")
            with open(same_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), sentinel)

    def test_result_path_default_vs_sweep(self):
        self.assertEqual(
            run_all.result_path("results", "mnist", "remove", 3, 2, 2000),
            Path("results/mnist_remove_s3_p2.json"),
        )
        self.assertEqual(
            run_all.result_path("results", "fashion", "bit", 1, 0, 500),
            Path("results/fashion_bit_s1_p0_t500.json"),
        )


if __name__ == "__main__":
    unittest.main()
