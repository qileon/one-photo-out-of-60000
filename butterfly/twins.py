from dataclasses import dataclass
import time
import numpy as np
import torch

from butterfly.data import first_used_step, make_batches, pick_picture_indices
from butterfly.net import (
    SmallCNN,
    count_params,
    evaluate,
    make_model,
    perturb_one_weight_ulp,
    setup_determinism,
    train_model,
)


CONDITIONS = ("same", "remove", "label", "pixel", "order", "bit", "seed")
DEFAULT_STEPS = 2000
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 0.02
DEFAULT_MOMENTUM = 0.9
N_MODEL_PARAMS = count_params(SmallCNN())


@dataclass
class BaseRun:
    dataset_name: str
    seed: int
    steps: int
    batch_size: int
    lr: float
    momentum: float
    batches: np.ndarray
    w0: torch.Tensor
    snapshots: dict
    w_end: torch.Tensor
    preds: np.ndarray
    top_probs: np.ndarray
    acc: float
    train_seconds: float


def distance_offsets(max_steps):
    offsets = []
    power = 1
    while power <= max_steps:
        for mult in (1, 2, 5):
            k = mult * power
            if k <= max_steps:
                offsets.append(k)
        power *= 10
    return offsets


def checkpoint_steps_for(enter_step, steps):
    max_after = steps - enter_step
    return [enter_step + k for k in distance_offsets(max_after)]


def plan_perturbation(condition, seed, picture_slot, picture_idx, batches, x_train_u8, y_train_np):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    first_step = first_used_step(batches, picture_idx)
    steps, batch_size = batches.shape
    n_train = len(y_train_np)
    cond_id = CONDITIONS.index(condition)
    rng = np.random.default_rng([seed, picture_slot, cond_id, 104729])

    info = {
        "condition": condition,
        "picture_idx": int(picture_idx),
        "first_used_step": int(first_step + 1),
        "enter_step": int(first_step),
    }

    if condition == "same":
        return info

    if condition == "remove":
        donor = int(rng.integers(0, n_train - 1))
        if donor >= picture_idx:
            donor += 1
        info["donor_idx"] = donor
        return info

    if condition == "label":
        old_label = int(y_train_np[picture_idx])
        new_label = int(rng.integers(0, 9))
        if new_label >= old_label:
            new_label += 1
        info["old_label"] = old_label
        info["new_label"] = new_label
        return info

    if condition == "pixel":
        row = int(rng.integers(0, x_train_u8.shape[2]))
        col = int(rng.integers(0, x_train_u8.shape[3]))
        old_val = int(x_train_u8[picture_idx, 0, row, col])
        if old_val == 0:
            delta = 1
        elif old_val == 255:
            delta = -1
        else:
            delta = 1 if int(rng.integers(0, 2)) == 1 else -1
        info["row"] = row
        info["col"] = col
        info["old_val"] = old_val
        info["new_val"] = old_val + delta
        return info

    if condition == "order":
        if steps < 2:
            raise ValueError("order condition requires at least 2 steps")
        if first_step > 0:
            later_batch = first_step
            pos_later = int(np.nonzero(batches[later_batch] == picture_idx)[0][0])
            pos_first = int(rng.integers(0, batch_size))
            other_idx = int(batches[0, pos_first])
        else:
            pos_first = int(np.nonzero(batches[0] == picture_idx)[0][0])
            later_batch = int(rng.integers(1, steps))
            candidates = np.nonzero(batches[later_batch] != picture_idx)[0]
            if len(candidates) == 0:
                raise ValueError("No distinct picture available in later batch for swap")
            pos_later = int(candidates[int(rng.integers(0, len(candidates)))])
            other_idx = int(batches[later_batch, pos_later])
        info["enter_step"] = 0
        info["swap_first_pos"] = pos_first
        info["swap_later_batch"] = later_batch
        info["swap_later_pos"] = pos_later
        info["other_idx"] = other_idx
        return info

    if condition == "bit":
        info["enter_step"] = 0
        info["param_idx"] = int(rng.integers(0, N_MODEL_PARAMS))
        return info

    if condition == "seed":
        info["enter_step"] = 0
        info["twin_seed"] = int(seed + 1000003)
        return info

    raise ValueError(f"Unhandled condition: {condition}")
