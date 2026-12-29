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


def train_base(
    dataset,
    seed,
    steps=DEFAULT_STEPS,
    checkpoint_steps=None,
    lr=DEFAULT_LR,
    momentum=DEFAULT_MOMENTUM,
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
):
    setup_determinism()
    dev = torch.device(device)
    batches = make_batches(len(dataset.y_train_np), batch_size, steps, seed)
    batches_dev = torch.from_numpy(batches).to(dev)
    t0 = time.perf_counter()
    model = make_model(seed, device=dev)
    w0, snapshots, w_end = train_model(
        model,
        dataset.x_train,
        dataset.y_train,
        batches_dev,
        lr=lr,
        momentum=momentum,
        checkpoint_steps=checkpoint_steps,
    )
    preds, top_probs, acc = evaluate(model, dataset.x_test, dataset.y_test_np)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    return BaseRun(
        dataset_name=dataset.name,
        seed=int(seed),
        steps=int(steps),
        batch_size=int(batch_size),
        lr=float(lr),
        momentum=float(momentum),
        batches=batches,
        w0=w0,
        snapshots=snapshots,
        w_end=w_end,
        preds=preds,
        top_probs=top_probs,
        acc=acc,
        train_seconds=elapsed,
    )


def run_twin(base_run, dataset, condition, picture_slot, picture_idx, device="cpu"):
    setup_determinism()
    dev = torch.device(device)
    info = plan_perturbation(
        condition,
        base_run.seed,
        picture_slot,
        picture_idx,
        base_run.batches,
        dataset.x_train_u8,
        dataset.y_train_np,
    )
    enter_step = info["enter_step"]
    ckpt_steps = checkpoint_steps_for(enter_step, base_run.steps)

    twin_batches = base_run.batches
    twin_seed = base_run.seed
    saved_x = None
    saved_y = None
    t0 = time.perf_counter()

    try:
        if condition == "remove":
            donor = info["donor_idx"]
            saved_x = dataset.x_train[picture_idx].clone()
            saved_y = dataset.y_train[picture_idx].clone()
            dataset.x_train[picture_idx] = dataset.x_train[donor]
            dataset.y_train[picture_idx] = dataset.y_train[donor]
        elif condition == "label":
            saved_y = dataset.y_train[picture_idx].clone()
            dataset.y_train[picture_idx] = info["new_label"]
        elif condition == "pixel":
            saved_x = dataset.x_train[picture_idx].clone()
            dataset.x_train[picture_idx, 0, info["row"], info["col"]] = info["new_val"] / 255.0
        elif condition == "order":
            twin_batches = base_run.batches.copy()
            p0 = info["swap_first_pos"]
            lb = info["swap_later_batch"]
            pl = info["swap_later_pos"]
            twin_batches[0, p0], twin_batches[lb, pl] = twin_batches[lb, pl], twin_batches[0, p0]
        elif condition == "seed":
            twin_seed = info["twin_seed"]
            twin_batches = make_batches(
                len(dataset.y_train_np),
                base_run.batch_size,
                base_run.steps,
                twin_seed,
            )

        batches_dev = torch.from_numpy(twin_batches).to(dev)
        model = make_model(twin_seed, device=dev)
        if condition == "bit":
            old_w, new_w = perturb_one_weight_ulp(model, info["param_idx"])
            info["old_weight"] = old_w
            info["new_weight"] = new_w

        _, twin_snaps, twin_w_end = train_model(
            model,
            dataset.x_train,
            dataset.y_train,
            batches_dev,
            lr=base_run.lr,
            momentum=base_run.momentum,
            checkpoint_steps=ckpt_steps,
        )
        twin_preds, twin_top_probs, _ = evaluate(model, dataset.x_test, dataset.y_test_np)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    finally:
        if saved_x is not None:
            dataset.x_train[picture_idx] = saved_x
        if saved_y is not None:
            dataset.y_train[picture_idx] = saved_y

    elapsed = time.perf_counter() - t0
    rel_end, dist_end, base_move_end = relative_distance(twin_w_end, base_run.w_end, base_run.w0)
    bit_identical = bool(torch.equal(twin_w_end, base_run.w_end))

    curve = []
    for step in ckpt_steps:
        if step in base_run.snapshots and step in twin_snaps:
            rel, dist, move = relative_distance(twin_snaps[step], base_run.snapshots[step], base_run.w0)
            curve.append(
                {
                    "after_steps": int(step - enter_step),
                    "step": int(step),
                    "rel_dist": float(rel),
                    "dist": float(dist),
                    "base_move": float(move),
                }
            )

    metrics = compute_metrics(
        base_run.preds,
        base_run.top_probs,
        twin_preds,
        twin_top_probs,
        dataset.y_test_np,
        rel_end,
        dist_end,
        base_move_end,
        curve,
        bit_identical=bit_identical,
    )
    result = {
        "dataset": base_run.dataset_name,
        "condition": condition,
        "seed": base_run.seed,
        "picture_slot": int(picture_slot),
        "steps": base_run.steps,
        "batch_size": base_run.batch_size,
        "lr": base_run.lr,
        "momentum": base_run.momentum,
        "base_seconds": round(base_run.train_seconds, 4),
        "twin_seconds": round(elapsed, 4),
        "perturbation": info,
    }
    result.update(metrics)
    return result


def run_pair(
    dataset,
    condition,
    seed,
    picture_slot=0,
    steps=DEFAULT_STEPS,
    lr=DEFAULT_LR,
    momentum=DEFAULT_MOMENTUM,
    batch_size=DEFAULT_BATCH_SIZE,
    device="cpu",
):
    batches = make_batches(len(dataset.y_train_np), batch_size, steps, seed)
    pic_indices = pick_picture_indices(batches, picture_slot + 1, seed)
    picture_idx = pic_indices[picture_slot]
    info = plan_perturbation(
        condition,
        seed,
        picture_slot,
        picture_idx,
        batches,
        dataset.x_train_u8,
        dataset.y_train_np,
    )
    ckpt_steps = checkpoint_steps_for(info["enter_step"], steps)
    base_run = train_base(
        dataset,
        seed,
        steps=steps,
        checkpoint_steps=ckpt_steps,
        lr=lr,
        momentum=momentum,
        batch_size=batch_size,
        device=device,
    )
    result = run_twin(base_run, dataset, condition, picture_slot, picture_idx, device=device)
    return base_run, result
