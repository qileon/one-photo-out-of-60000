import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


@dataclass
class Dataset:
    name: str
    x_train_u8: np.ndarray
    y_train_np: np.ndarray
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    y_test_np: np.ndarray


def resolve_data_dir(data_dir=None):
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("PHOTO_DATA")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_DATA_DIR


def load_dataset(name, device="cpu", data_dir=None):
    if name not in ("mnist", "fashion"):
        raise ValueError(f"Unknown dataset: {name}")
    path = resolve_data_dir(data_dir) / f"{name}.npz"
    with np.load(path) as data:
        x_train_u8 = np.ascontiguousarray(data["x_train"], dtype=np.uint8)[:, None, :, :]
        y_train_np = np.ascontiguousarray(data["y_train"], dtype=np.int64)
        x_test_u8 = np.ascontiguousarray(data["x_test"], dtype=np.uint8)[:, None, :, :]
        y_test_np = np.ascontiguousarray(data["y_test"], dtype=np.int64)

    dev = torch.device(device)
    x_train = torch.from_numpy(x_train_u8.astype(np.float32) / 255.0).to(dev)
    y_train = torch.from_numpy(y_train_np).to(dev)
    x_test = torch.from_numpy(x_test_u8.astype(np.float32) / 255.0).to(dev)
    y_test = torch.from_numpy(y_test_np).to(dev)
    return Dataset(
        name=name,
        x_train_u8=x_train_u8,
        y_train_np=y_train_np,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        y_test_np=y_test_np,
    )


def make_batches(n_train, batch_size, steps, seed):
    rng = np.random.default_rng(seed)
    needed = steps * batch_size
    parts = []
    total = 0
    while total < needed:
        perm = rng.permutation(n_train).astype(np.int64)
        parts.append(perm)
        total += n_train
    flat = np.concatenate(parts)[:needed]
    return np.ascontiguousarray(flat.reshape(steps, batch_size))


def pick_picture_indices(batches, n_pictures, seed):
    used = np.unique(batches)
    if n_pictures > len(used):
        raise ValueError(f"Requested {n_pictures} pictures, only {len(used)} used in training")
    rng = np.random.default_rng(seed + 7919)
    chosen = rng.permutation(used)[:n_pictures]
    return [int(i) for i in chosen]


def first_used_step(batches, picture_idx):
    hits = np.nonzero(np.any(batches == picture_idx, axis=1))[0]
    if len(hits) == 0:
        raise ValueError(f"Picture {picture_idx} is not used in any training batch")
    return int(hits[0])
