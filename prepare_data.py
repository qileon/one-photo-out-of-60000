"""Download MNIST and Fashion-MNIST and save them as npz files.

Needs pyarrow and pillow. The training code only needs torch and numpy.
"""
import io
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HUB = "https://huggingface.co/datasets/{}/resolve/main/{}/{}-00000-of-00001.parquet"
SOURCES = {
    "mnist": ("mnist", "ylecun/mnist", "mnist"),
    "fashion": ("fashion", "zalando-datasets/fashion_mnist", "fashion_mnist"),
}
DATA = Path(__file__).resolve().parent.parent / "data"


def load_split(short, repo, folder, split):
    path = DATA / "raw" / f"{short}_{split}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HUB.format(repo, folder, split), path)
    table = pq.read_table(path)
    images = np.stack([
        np.asarray(Image.open(io.BytesIO(row["bytes"])).convert("L"))
        for row in table["image"].to_pylist()
    ])
    labels = np.asarray(table["label"].to_pylist(), dtype=np.int64)
    return images, labels - labels.min()


def main():
    for name, source in SOURCES.items():
        out = DATA / f"{name}.npz"
        if out.exists():
            print(name, "already there")
            continue
        x_train, y_train = load_split(*source, "train")
        x_test, y_test = load_split(*source, "test")
        np.savez_compressed(out, x_train=x_train, y_train=y_train,
                            x_test=x_test, y_test=y_test)
        print(name, x_train.shape, x_test.shape, np.bincount(y_test))


if __name__ == "__main__":
    main()
