import argparse
import base64
import json
import os
from pathlib import Path
import numpy as np


def resolve_data_dir(data_dir=None):
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("PHOTO_DATA")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "data"


def shrink_14x14(images_u8):
    # Average each 2x2 block from 28x28 to 14x14.
    n = images_u8.shape[0]
    blocks = images_u8.reshape(n, 14, 2, 14, 2).astype(np.float32)
    shrunk = np.rint(blocks.mean(axis=(2, 4))).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(shrunk)


def pick_stratified(labels, total, seed):
    per_class = total // 10
    rng = np.random.default_rng(seed)
    picked = []
    for cls in range(10):
        idx = np.nonzero(labels == cls)[0]
        chosen = rng.choice(idx, size=per_class, replace=False)
        picked.append(chosen)
    all_idx = np.concatenate(picked)
    rng.shuffle(all_idx)
    return all_idx


def encode_b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def export_demo_data(data_dir=None, out_path="docs/data.js", n_train=1000, n_test=1000, seed=42):
    mnist_path = resolve_data_dir(data_dir) / "mnist.npz"
    with np.load(mnist_path) as data:
        x_train = np.asarray(data["x_train"], dtype=np.uint8)
        y_train = np.asarray(data["y_train"], dtype=np.uint8)
        x_test = np.asarray(data["x_test"], dtype=np.uint8)
        y_test = np.asarray(data["y_test"], dtype=np.uint8)

    tr_idx = pick_stratified(y_train, n_train, seed)
    te_idx = pick_stratified(y_test, n_test, seed + 1)

    x_tr_14 = shrink_14x14(x_train[tr_idx])
    y_tr = y_train[tr_idx]
    x_te_14 = shrink_14x14(x_test[te_idx])
    y_te = y_test[te_idx]

    payload = {
        "size": 14,
        "nTrain": int(n_train),
        "nTest": int(n_test),
        "trainImagesB64": encode_b64(x_tr_14),
        "trainLabelsB64": encode_b64(y_tr),
        "testImagesB64": encode_b64(x_te_14),
        "testLabelsB64": encode_b64(y_te),
    }

    js = (
        "(function (root) {\n"
        "  var DEMO_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n"
        "  if (typeof module !== \"undefined\" && module.exports) {\n"
        "    module.exports = DEMO_DATA;\n"
        "  } else {\n"
        "    root.DEMO_DATA = DEMO_DATA;\n"
        "  }\n"
        "})(typeof globalThis !== \"undefined\" ? globalThis : this);\n"
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(js, encoding="utf-8")
    size_kb = out.stat().st_size / 1024.0
    print(f"Wrote {out} ({size_kb:.1f} KB)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Export 14x14 MNIST subset to docs/data.js.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default="docs/data.js")
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    export_demo_data(
        data_dir=args.data_dir,
        out_path=args.out,
        n_train=args.n_train,
        n_test=args.n_test,
        seed=args.seed,
    )
