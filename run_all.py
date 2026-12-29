import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import tempfile
from pathlib import Path
import torch

from butterfly.data import load_dataset, make_batches, pick_picture_indices
from butterfly.net import setup_determinism
from butterfly.twins import (
    CONDITIONS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LR,
    DEFAULT_MOMENTUM,
    DEFAULT_STEPS,
    checkpoint_steps_for,
    plan_perturbation,
    run_twin,
    train_base,
)


SWEEP_STEPS = (250, 500, 1000, 2000, 4000, 8000)
SWEEP_CONDITIONS = ("remove", "bit")
ONCE_PER_BASE = ("same", "seed")


def result_path(out_dir, dataset_name, condition, seed, picture_slot, steps):
    out = Path(out_dir)
    if steps == DEFAULT_STEPS:
        name = f"{dataset_name}_{condition}_s{seed}_p{picture_slot}.json"
    else:
        name = f"{dataset_name}_{condition}_s{seed}_p{picture_slot}_t{steps}.json"
    return out / name


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def parse_str_list(values):
    out = []
    for v in values:
        for part in v.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def parse_int_list(values):
    return [int(x) for x in parse_str_list(values)]


def build_jobs(datasets, conditions, seeds, pictures, steps_list):
    jobs = {}
    for dataset_name in datasets:
        for steps in steps_list:
            for seed in seeds:
                pairs = []
                for condition in conditions:
                    if condition in ONCE_PER_BASE:
                        pairs.append((condition, pictures[0]))
                    else:
                        for pic_slot in pictures:
                            pairs.append((condition, pic_slot))
                if pairs:
                    jobs[(dataset_name, steps, seed)] = pairs
    return jobs


def execute_jobs(
    jobs,
    out_dir="results",
    device=None,
    lr=DEFAULT_LR,
    momentum=DEFAULT_MOMENTUM,
    batch_size=DEFAULT_BATCH_SIZE,
    data_dir=None,
    stream=None,
):
    setup_determinism()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if stream is None:
        stream = sys.stdout

    by_dataset = {}
    for (dataset_name, steps, seed), pairs in jobs.items():
        pending = [
            (cond, pic)
            for (cond, pic) in pairs
            if not result_path(out_dir, dataset_name, cond, seed, pic, steps).exists()
        ]
        if pending:
            by_dataset.setdefault(dataset_name, []).append((steps, seed, pending))

    completed = []
    for dataset_name, runs in by_dataset.items():
        dataset = load_dataset(dataset_name, device=device, data_dir=data_dir)
        for steps, seed, pending in runs:
            batches = make_batches(len(dataset.y_train_np), batch_size, steps, seed)
            max_slot = max(pic for _, pic in pending)
            pic_indices = pick_picture_indices(batches, max_slot + 1, seed)

            needed_ckpts = set()
            for cond, pic_slot in pending:
                info = plan_perturbation(
                    cond,
                    seed,
                    pic_slot,
                    pic_indices[pic_slot],
                    batches,
                    dataset.x_train_u8,
                    dataset.y_train_np,
                )
                needed_ckpts.update(checkpoint_steps_for(info["enter_step"], steps))

            base_run = train_base(
                dataset,
                seed,
                steps=steps,
                checkpoint_steps=needed_ckpts,
                lr=lr,
                momentum=momentum,
                batch_size=batch_size,
                device=device,
            )

            for cond, pic_slot in pending:
                path = result_path(out_dir, dataset_name, cond, seed, pic_slot, steps)
                if path.exists():
                    continue
                res = run_twin(
                    base_run,
                    dataset,
                    cond,
                    pic_slot,
                    pic_indices[pic_slot],
                    device=device,
                )
                write_json_atomic(path, res)
                completed.append(path)
                line = (
                    f"{dataset_name} {cond} s{seed} p{pic_slot} "
                    f"steps={steps} changed={res['n_changed']} "
                    f"acc={res['base_acc']:.4f}/{res['twin_acc']:.4f} "
                    f"rel_w={res['rel_weight_dist_end']:.6f} "
                    f"same={int(res['bit_identical'])} "
                    f"{res['base_seconds']:.2f}s+{res['twin_seconds']:.2f}s\n"
                )
                stream.write(line)
                stream.flush()

        del dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return completed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run twin network experiments.")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", default=None)
    parser.add_argument("--pictures", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--device", default=None)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.smoke:
        datasets = parse_str_list(args.datasets) if args.datasets else ["mnist"]
        conditions = parse_str_list(args.conditions) if args.conditions else ["same", "remove"]
        seeds = parse_int_list(args.seeds) if args.seeds else [0]
        pictures = parse_int_list(args.pictures) if args.pictures else [0]
        steps_list = [args.steps if args.steps is not None else 20]
    elif args.sweep:
        datasets = parse_str_list(args.datasets) if args.datasets else ["mnist", "fashion"]
        conditions = parse_str_list(args.conditions) if args.conditions else list(SWEEP_CONDITIONS)
        seeds = parse_int_list(args.seeds) if args.seeds else list(range(5))
        pictures = parse_int_list(args.pictures) if args.pictures else list(range(2))
        steps_list = [args.steps] if args.steps is not None else list(SWEEP_STEPS)
    else:
        datasets = parse_str_list(args.datasets) if args.datasets else ["mnist", "fashion"]
        conditions = parse_str_list(args.conditions) if args.conditions else list(CONDITIONS)
        seeds = parse_int_list(args.seeds) if args.seeds else list(range(10))
        pictures = parse_int_list(args.pictures) if args.pictures else list(range(5))
        steps_list = [args.steps if args.steps is not None else DEFAULT_STEPS]

    for cond in conditions:
        if cond not in CONDITIONS:
            raise ValueError(f"Unknown condition: {cond}")

    jobs = build_jobs(datasets, conditions, seeds, pictures, steps_list)
    execute_jobs(
        jobs,
        out_dir=args.out_dir,
        device=args.device,
        lr=args.lr,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
