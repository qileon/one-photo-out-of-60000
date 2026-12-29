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


def relative_distance(w_twin, w_base, w0):
    dist = float(torch.linalg.vector_norm(w_twin - w_base).item())
    base_move = float(torch.linalg.vector_norm(w_base - w0).item())
    if base_move == 0.0:
        rel = 0.0 if dist == 0.0 else float("inf")
    else:
        rel = dist / base_move
    return rel, dist, base_move


def compute_metrics(
    base_preds,
    base_top_probs,
    twin_preds,
    twin_top_probs,
    y_test_np,
    rel_weight_dist_end,
    weight_dist_end,
    base_move_end,
    rel_weight_dist_curve,
    bit_identical=False,
):
    base_preds = np.asarray(base_preds, dtype=np.int64)
    twin_preds = np.asarray(twin_preds, dtype=np.int64)
    base_top_probs = np.asarray(base_top_probs, dtype=np.float32)
    twin_top_probs = np.asarray(twin_top_probs, dtype=np.float32)
    y_test_np = np.asarray(y_test_np, dtype=np.int64)

    changed_mask = base_preds != twin_preds
    n_changed = int(changed_mask.sum())
    base_correct = base_preds == y_test_np
    twin_correct = twin_preds == y_test_np
    base_acc = float(base_correct.mean())
    twin_acc = float(twin_correct.mean())
    n_fixed = int((~base_correct & twin_correct).sum())
    n_broken = int((base_correct & ~twin_correct).sum())

    if n_changed > 0:
        changed_probs = base_top_probs[changed_mask]
        unsure_05 = float((changed_probs < 0.5).mean())
        unsure_09 = float((changed_probs < 0.9).mean())
    else:
        unsure_05 = 0.0
        unsure_09 = 0.0

    mean_abs_top_prob_diff = float(np.abs(twin_top_probs - base_top_probs).mean())
    changed_idx = np.nonzero(changed_mask)[0]
    changed_answers = [
        [int(i), int(base_preds[i]), int(twin_preds[i])] for i in changed_idx
    ]

    return {
        "n_changed": n_changed,
        "n_test": int(len(y_test_np)),
        "base_acc": base_acc,
        "twin_acc": twin_acc,
        "n_fixed": n_fixed,
        "n_broken": n_broken,
        "changed_unsure_05": unsure_05,
        "changed_unsure_09": unsure_09,
        "mean_abs_top_prob_diff": mean_abs_top_prob_diff,
        "rel_weight_dist_end": float(rel_weight_dist_end),
        "weight_dist_end": float(weight_dist_end),
        "base_move_end": float(base_move_end),
        "rel_weight_dist_curve": rel_weight_dist_curve,
        "bit_identical": bool(bit_identical),
        "changed_answers": changed_answers,
    }
