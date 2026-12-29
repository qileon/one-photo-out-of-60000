import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


CONDITION_ORDER = ("same", "pixel", "bit", "order", "remove", "label", "seed")

CONDITION_LABELS = {
    "same": "Nothing (control)",
    "pixel": "One pixel, by 1/255",
    "bit": "One starting weight, by the smallest step",
    "order": "Two photos swap places",
    "remove": "One photo replaced",
    "label": "One label wrong",
    "seed": "Other random seed",
}

CONDITION_SHORT = {
    "same": "Nothing",
    "pixel": "One pixel",
    "bit": "One weight bit",
    "order": "Two photos swapped",
    "remove": "One photo replaced",
    "label": "One label wrong",
    "seed": "Other random seed",
}

DATASET_LABELS = {
    "mnist": "MNIST",
    "fashion": "Fashion-MNIST",
}

FASHION_CLASSES = (
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot",
)

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"

CONDITION_COLORS = {
    "same": "#888888",
    "pixel": "#17a2b8",
    "bit": "#7c5cbf",
    "order": "#2e9f63",
    "remove": BLUE,
    "label": ORANGE,
    "seed": "#c84b31",
}


def setup_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "xtick.color": MUTED_COLOR,
            "ytick.color": MUTED_COLOR,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
        }
    )


def resolve_data_dir(data_dir=None):
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("PHOTO_DATA")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "data"


def load_results(results_dir):
    results_path = Path(results_dir)
    if not results_path.exists():
        return []
    records = []
    for p in sorted(results_path.glob("*.json")):
        if p.name.startswith(".tmp_"):
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "dataset" in data and "condition" in data:
                data["_file"] = p.name
                records.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return records


def pick_main_steps(records):
    step_counts = Counter(int(r.get("steps", 2000)) for r in records)
    if 2000 in step_counts:
        return 2000
    if not step_counts:
        return 2000
    return step_counts.most_common(1)[0][0]


def ordered_datasets(records):
    present = {r["dataset"] for r in records}
    out = [d for d in ("mnist", "fashion") if d in present]
    for d in sorted(present):
        if d not in out:
            out.append(d)
    return out


def dataset_title(name):
    return DATASET_LABELS.get(name, name)


def class_name(dataset_name, label):
    idx = int(label)
    if dataset_name == "fashion" and 0 <= idx < len(FASHION_CLASSES):
        return FASHION_CLASSES[idx]
    return str(idx)


def load_npz_images(dataset_name, data_dir):
    path = resolve_data_dir(data_dir) / f"{dataset_name}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return {
            "x_train": np.asarray(data["x_train"], dtype=np.uint8),
            "y_train": np.asarray(data["y_train"], dtype=np.int64),
            "x_test": np.asarray(data["x_test"], dtype=np.uint8),
            "y_test": np.asarray(data["y_test"], dtype=np.int64),
        }


def save_fig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def style_axes(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="both", length=3, width=0.7, color="#cccccc")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.6)


def make_empty_figure(out_path, title, message):
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    ax.axis("off")
    ax.text(0.5, 0.58, title, ha="center", va="center", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.text(0.5, 0.42, message, ha="center", va="center", fontsize=9.5, color=MUTED_COLOR)
    save_fig(fig, out_path)


def plot_changed(main_records, out_dir):
    datasets = ordered_datasets(main_records)
    if not datasets:
        make_empty_figure(out_dir / "changed.png", "Changed test answers", "No result files found.")
        return

    n_panels = len(datasets)
    fig_w = 9.2
    fig_h = 4.2
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h), sharey=True)
    if n_panels == 1:
        axes = [axes]

    y_pos = np.arange(len(CONDITION_ORDER))
    labels = [CONDITION_LABELS[c] for c in CONDITION_ORDER]

    for ax, ds in zip(axes, datasets):
        ds_recs = [r for r in main_records if r["dataset"] == ds]
        by_cond = defaultdict(list)
        for r in ds_recs:
            by_cond[r["condition"]].append(int(r["n_changed"]))

        max_val = max((v for vals in by_cond.values() for v in vals), default=10)
        x_pad = max(max_val * 0.22, 6.0)

        for idx, cond in enumerate(CONDITION_ORDER):
            vals = by_cond.get(cond, [])
            if not vals:
                continue
            vals_arr = np.asarray(vals, dtype=np.float64)
            rng = np.random.default_rng(1000 + idx)
            if len(vals_arr) > 1:
                jitter = rng.uniform(-0.18, 0.18, size=len(vals_arr))
            else:
                jitter = np.zeros(1)
            ax.scatter(
                vals_arr,
                np.full_like(vals_arr, idx, dtype=np.float64) + jitter,
                s=22,
                color=BLUE,
                alpha=0.55,
                edgecolors="none",
                zorder=3,
            )
            mean_val = float(vals_arr.mean())
            ax.plot(
                [mean_val, mean_val],
                [idx - 0.3, idx + 0.3],
                color=TEXT_COLOR,
                linewidth=1.8,
                zorder=4,
            )
            label_x = float(max(vals_arr.max(), mean_val)) + max(max_val * 0.025, 0.8)
            label_text = f"{mean_val:.1f}" if mean_val != int(mean_val) else f"{int(mean_val)}"
            ax.text(
                label_x,
                idx,
                label_text,
                va="center",
                ha="left",
                fontsize=8.3,
                color=TEXT_COLOR,
                fontweight="normal",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(left=-max(max_val * 0.03, 0.8), right=max_val + x_pad)
        ax.set_xlabel("Changed test answers (of 10,000)")
        ax.set_title(dataset_title(ds), loc="left", pad=8)
        style_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)

    axes[0].invert_yaxis()
    fig.suptitle("Test answers that differ between twin and base", x=0.02, ha="left", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, out_dir / "changed.png")


def spread_log_labels(y_values, min_gap=0.22):
    if not y_values:
        return []
    order = np.argsort(y_values)
    adjusted = np.array([y_values[i] for i in order], dtype=np.float64)
    for _ in range(12):
        for i in range(1, len(adjusted)):
            if adjusted[i] - adjusted[i - 1] < min_gap:
                mid = 0.5 * (adjusted[i] + adjusted[i - 1])
                adjusted[i - 1] = mid - 0.5 * min_gap
                adjusted[i] = mid + 0.5 * min_gap
    out = [0.0] * len(y_values)
    for pos, orig_idx in enumerate(order):
        out[orig_idx] = float(adjusted[pos])
    return out


def plot_growth(main_records, out_dir):
    datasets = ordered_datasets(main_records)
    if not datasets:
        make_empty_figure(out_dir / "growth.png", "Relative weight distance over training", "No result files found.")
        return

    n_panels = len(datasets)
    fig, axes = plt.subplots(1, n_panels, figsize=(9.2, 4.4), sharey=True)
    if n_panels == 1:
        axes = [axes]

    global_y_min = float("inf")
    global_y_max = 0.0
    panel_series = {}

    for ds in datasets:
        ds_recs = [r for r in main_records if r["dataset"] == ds]
        series = []
        for cond in CONDITION_ORDER:
            if cond == "same":
                continue
            by_step = defaultdict(list)
            for r in ds_recs:
                if r["condition"] != cond:
                    continue
                for pt in r.get("rel_weight_dist_curve", []):
                    step = int(pt.get("after_steps", 0))
                    val = float(pt.get("rel_dist", 0.0))
                    if step > 0 and val > 0.0 and math.isfinite(val):
                        by_step[step].append(val)
            if not by_step:
                continue
            # Late changes have no value for the last points. Keep the points that all runs have.
            full = max(len(v) for v in by_step.values())
            xs = sorted(k for k, v in by_step.items() if len(v) == full)
            meds = [float(np.median(by_step[s])) for s in xs]
            lows = [float(np.min(by_step[s])) for s in xs]
            highs = [float(np.max(by_step[s])) for s in xs]
            global_y_min = min(global_y_min, min(lows))
            global_y_max = max(global_y_max, max(highs))
            series.append((cond, np.array(xs), np.array(meds), np.array(lows), np.array(highs)))
        panel_series[ds] = series

    if not math.isfinite(global_y_min) or global_y_max <= 0:
        make_empty_figure(
            out_dir / "growth.png",
            "Relative weight distance over training",
            "No positive weight distance curves found.",
        )
        return

    y_lo = 10 ** math.floor(math.log10(global_y_min) - 0.15)
    y_hi = 10 ** math.ceil(math.log10(global_y_max) + 0.15)

    for ax, ds in zip(axes, datasets):
        series = panel_series[ds]
        max_x = max((float(xs[-1]) for _, xs, _, _, _ in series), default=1000.0)
        end_log_y = []
        end_info = []

        for cond, xs, meds, lows, highs in series:
            color = CONDITION_COLORS.get(cond, BLUE)
            ax.fill_between(xs, lows, highs, color=color, alpha=0.13, linewidth=0, zorder=2)
            ax.plot(xs, meds, color=color, linewidth=1.7, zorder=3)
            ax.scatter([xs[-1]], [meds[-1]], s=14, color=color, zorder=4)
            end_log_y.append(math.log10(meds[-1]))
            end_info.append((cond, xs[-1], meds[-1], color))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(0.85, max_x * 6.5 if n_panels == 2 else max_x * 3.5)
        style_axes(ax, grid_axis="both")
        ax.set_xlabel("Steps after change enters")
        ax.set_title(dataset_title(ds), loc="left", pad=8)

        log_span = math.log10(y_hi) - math.log10(y_lo)
        min_gap = max(log_span * 0.075, 0.22)
        placed_log_y = spread_log_labels(end_log_y, min_gap=min_gap)

        for (cond, x_end, y_end, color), ly in zip(end_info, placed_log_y):
            y_label = 10 ** ly
            x_text = x_end * 1.18
            if abs(ly - math.log10(y_end)) > 0.08:
                ax.plot(
                    [x_end * 1.03, x_text * 0.96],
                    [y_end, y_label],
                    color=color,
                    linewidth=0.7,
                    alpha=0.65,
                )
            ax.text(
                x_text,
                y_label,
                CONDITION_SHORT[cond],
                color=color,
                fontsize=8.0,
                va="center",
                ha="left",
                fontweight="normal",
            )

    axes[0].set_ylabel("Relative weight distance")
    fig.suptitle(
        "Relative weight distance after change enters (median and range)",
        x=0.02,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, out_dir / "growth.png")


def plot_fixed_broken(main_records, out_dir):
    datasets = ordered_datasets(main_records)
    if not datasets:
        make_empty_figure(out_dir / "fixed_broken.png", "Answers fixed and broken", "No result files found.")
        return

    n_panels = len(datasets)
    fig, axes = plt.subplots(1, n_panels, figsize=(9.2, 4.2), sharey=True)
    if n_panels == 1:
        axes = [axes]

    y_pos = np.arange(len(CONDITION_ORDER))
    labels = [CONDITION_LABELS[c] for c in CONDITION_ORDER]

    for ax, ds in zip(axes, datasets):
        ds_recs = [r for r in main_records if r["dataset"] == ds]
        fixed_means = []
        broken_means = []
        present_mask = []
        for cond in CONDITION_ORDER:
            recs = [r for r in ds_recs if r["condition"] == cond]
            if recs:
                fixed_means.append(float(np.mean([r["n_fixed"] for r in recs])))
                broken_means.append(float(np.mean([r["n_broken"] for r in recs])))
                present_mask.append(True)
            else:
                fixed_means.append(0.0)
                broken_means.append(0.0)
                present_mask.append(False)

        max_side = max(max(fixed_means, default=0.0), max(broken_means, default=0.0), 5.0)
        pad = max(max_side * 0.28, 2.5)

        ax.barh(y_pos, fixed_means, height=0.58, color=BLUE, label="Fixed", zorder=3)
        ax.barh(y_pos, [-b for b in broken_means], height=0.58, color=ORANGE, label="Broken", zorder=3)
        ax.axvline(0, color=TEXT_COLOR, linewidth=0.9, zorder=4)

        offset = max(max_side * 0.03, 0.4)
        for idx, (f_val, b_val, ok) in enumerate(zip(fixed_means, broken_means, present_mask)):
            if not ok:
                continue
            if f_val > 0 or b_val == 0:
                ax.text(
                    f_val + offset,
                    idx,
                    f"{f_val:.1f}" if f_val != int(f_val) else f"{int(f_val)}",
                    va="center",
                    ha="left",
                    fontsize=8.0,
                    color=BLUE if f_val > 0 else MUTED_COLOR,
                )
            if b_val > 0:
                ax.text(
                    -b_val - offset,
                    idx,
                    f"{b_val:.1f}" if b_val != int(b_val) else f"{int(b_val)}",
                    va="center",
                    ha="right",
                    fontsize=8.0,
                    color=ORANGE,
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlim(-(max_side + pad), max_side + pad)
        ticks = ax.get_xticks()
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{int(abs(t))}" if abs(t) == int(abs(t)) else f"{abs(t):.1f}" for t in ticks])
        ax.set_xlabel("Mean test answers (broken left, fixed right)")
        ax.set_title(dataset_title(ds), loc="left", pad=8)
        style_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)

    axes[0].invert_yaxis()
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper right",
        bbox_to_anchor=(0.99, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle("Mean test answers fixed and broken per condition", x=0.02, ha="left", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, out_dir / "fixed_broken.png")


def matched_sweep(recs):
    """Keep the runs that exist at more than one length, so every point compares the same runs."""
    def key(r):
        return r["dataset"], r["condition"], r["seed"], r["picture_slot"]
    lengths = Counter(key(r) for r in recs)
    return [r for r in recs if lengths[key(r)] > 1] or recs


def plot_steps(records, out_dir):
    sweep_conds = ("remove", "bit")
    sweep_recs = matched_sweep([r for r in records if r["condition"] in sweep_conds])
    datasets = ordered_datasets(sweep_recs)
    if not datasets:
        make_empty_figure(out_dir / "steps.png", "Training length sweep", "No remove or bit result files found.")
        return

    n_cols = len(datasets)
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(9.2, 5.2),
        sharex="col",
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    cond_styles = {
        "remove": (BLUE, "o", "One photo replaced"),
        "bit": (ORANGE, "s", "One starting weight bit"),
    }

    for col, ds in enumerate(datasets):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ds_recs = [r for r in sweep_recs if r["dataset"] == ds]
        all_steps = sorted({int(r["steps"]) for r in ds_recs})

        for cond in sweep_conds:
            by_step = defaultdict(list)
            for r in ds_recs:
                if r["condition"] == cond:
                    by_step[int(r["steps"])].append(int(r["n_changed"]))
            if not by_step:
                continue
            xs = sorted(by_step.keys())
            means = [float(np.mean(by_step[s])) for s in xs]
            lows = [float(np.min(by_step[s])) for s in xs]
            highs = [float(np.max(by_step[s])) for s in xs]
            color, marker, label = cond_styles[cond]
            ax_top.fill_between(xs, lows, highs, color=color, alpha=0.14, linewidth=0, zorder=2)
            ax_top.plot(xs, means, color=color, marker=marker, markersize=4.5, linewidth=1.7, label=label, zorder=3)

        acc_by_step = defaultdict(list)
        seen_base = set()
        for r in ds_recs:
            key = (int(r["steps"]), int(r["seed"]))
            if key not in seen_base:
                seen_base.add(key)
                acc_by_step[int(r["steps"])].append(float(r["base_acc"]) * 100.0)
        acc_xs = sorted(acc_by_step.keys())
        acc_means = [float(np.mean(acc_by_step[s])) for s in acc_xs]
        acc_lows = [float(np.min(acc_by_step[s])) for s in acc_xs]
        acc_highs = [float(np.max(acc_by_step[s])) for s in acc_xs]
        ax_bot.fill_between(acc_xs, acc_lows, acc_highs, color=BLUE, alpha=0.14, linewidth=0, zorder=2)
        ax_bot.plot(acc_xs, acc_means, color=BLUE, marker="o", markersize=4.2, linewidth=1.6, zorder=3)

        for ax in (ax_top, ax_bot):
            if len(all_steps) > 1:
                ax.set_xscale("log")
                ax.set_xticks(all_steps)
                ax.set_xticklabels([str(s) for s in all_steps])
                ax.minorticks_off()
            else:
                ax.set_xticks(all_steps)
                ax.set_xticklabels([str(s) for s in all_steps])
            style_axes(ax, grid_axis="both")

        ax_top.set_title(dataset_title(ds), loc="left", pad=8)
        ax_top.set_ylim(bottom=0)
        ax_bot.set_xlabel("Training steps")
        if acc_lows:
            lo_acc = max(0.0, math.floor(min(acc_lows) - 2.0))
            hi_acc = min(100.0, math.ceil(max(acc_highs) + 1.0))
            if hi_acc - lo_acc < 4.0:
                lo_acc = max(0.0, hi_acc - 4.0)
            ax_bot.set_ylim(lo_acc, hi_acc)

    axes[0, 0].set_ylabel("Changed test answers")
    axes[1, 0].set_ylabel("Base test accuracy (%)")
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            leg_labels,
            loc="upper left",
            bbox_to_anchor=(0.015, 0.955),
            ncol=2,
            frameon=False,
            fontsize=8.8,
        )
    fig.suptitle("Changed test answers and test accuracy by training length", x=0.02, ha="left", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91], h_pad=0.9, w_pad=1.6)
    save_fig(fig, out_dir / "steps.png")


def pick_dataset_for_examples(main_records):
    datasets = ordered_datasets(main_records)
    for ds in datasets:
        if any(r["condition"] == "remove" and r.get("changed_answers") for r in main_records if r["dataset"] == ds):
            return ds
    return datasets[0] if datasets else None


def plot_flipped(main_records, out_dir, data_dir):
    ds = pick_dataset_for_examples(main_records)
    if ds is None:
        make_empty_figure(out_dir / "flipped.png", "Examples of changed test images", "No remove runs found.")
        return

    remove_runs = [r for r in main_records if r["dataset"] == ds and r["condition"] == "remove"]
    if not remove_runs:
        make_empty_figure(out_dir / "flipped.png", "Examples of changed test images", "No remove runs found.")
        return

    imgs = load_npz_images(ds, data_dir)
    if imgs is None:
        make_empty_figure(out_dir / "flipped.png", "Examples of changed test images", f"Dataset file {ds}.npz not found.")
        return

    remove_runs_sorted = sorted(remove_runs, key=lambda r: (-len(r.get("changed_answers", [])), r["seed"], r["picture_slot"]))
    primary = remove_runs_sorted[0]
    examples = []
    seen_idx = set()
    for run in remove_runs_sorted:
        for item in run.get("changed_answers", []):
            t_idx, old_pred, new_pred = int(item[0]), int(item[1]), int(item[2])
            if t_idx not in seen_idx:
                seen_idx.add(t_idx)
                examples.append((t_idx, old_pred, new_pred))
            if len(examples) >= 12:
                break
        if len(examples) >= 12:
            break

    fig = plt.figure(figsize=(9.2, 4.1))
    outer = GridSpec(1, 2, width_ratios=[1.15, 4.6], wspace=0.18, figure=fig)

    left_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.45)
    pert = primary.get("perturbation", {})
    pic_idx = pert.get("picture_idx")
    donor_idx = pert.get("donor_idx")

    ax_orig = fig.add_subplot(left_gs[0])
    if pic_idx is not None and 0 <= int(pic_idx) < len(imgs["x_train"]):
        ax_orig.imshow(imgs["x_train"][int(pic_idx)], cmap="gray_r", vmin=0, vmax=255)
        lbl = class_name(ds, imgs["y_train"][int(pic_idx)])
        ax_orig.set_title(f"Removed ({lbl})", fontsize=8.5, pad=4, color=TEXT_COLOR)
    else:
        ax_orig.text(0.5, 0.5, "N/A", ha="center", va="center", color=MUTED_COLOR)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])
    for sp in ax_orig.spines.values():
        sp.set_visible(True)
        sp.set_color(ORANGE)
        sp.set_linewidth(1.1)

    ax_donor = fig.add_subplot(left_gs[1])
    if donor_idx is not None and 0 <= int(donor_idx) < len(imgs["x_train"]):
        ax_donor.imshow(imgs["x_train"][int(donor_idx)], cmap="gray_r", vmin=0, vmax=255)
        lbl = class_name(ds, imgs["y_train"][int(donor_idx)])
        ax_donor.set_title(f"Replaced with ({lbl})", fontsize=8.5, pad=4, color=TEXT_COLOR)
    else:
        ax_donor.text(0.5, 0.5, "N/A", ha="center", va="center", color=MUTED_COLOR)
    ax_donor.set_xticks([])
    ax_donor.set_yticks([])
    for sp in ax_donor.spines.values():
        sp.set_visible(True)
        sp.set_color(BLUE)
        sp.set_linewidth(1.1)

    right_gs = GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[1], hspace=0.42, wspace=0.18)
    for slot in range(12):
        ax = fig.add_subplot(right_gs[slot // 6, slot % 6])
        if slot < len(examples):
            t_idx, old_pred, new_pred = examples[slot]
            ax.imshow(imgs["x_test"][t_idx], cmap="gray_r", vmin=0, vmax=255)
            old_lbl = class_name(ds, old_pred)
            new_lbl = class_name(ds, new_pred)
            ax.set_xlabel(f"{old_lbl} to {new_lbl}", fontsize=8.0, labelpad=3, color=TEXT_COLOR)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#dddddd")
                sp.set_linewidth(0.7)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Replaced training photo and changed test images ({dataset_title(ds)})",
        x=0.02,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, out_dir / "flipped.png")


def plot_unstable(main_records, out_dir, data_dir):
    ds = pick_dataset_for_examples(main_records)
    if ds is None:
        make_empty_figure(out_dir / "unstable.png", "Concentration of changed test answers", "No remove runs found.")
        return

    remove_runs = [r for r in main_records if r["dataset"] == ds and r["condition"] == "remove"]
    if not remove_runs:
        make_empty_figure(out_dir / "unstable.png", "Concentration of changed test answers", "No remove runs found.")
        return

    counts = Counter()
    for r in remove_runs:
        for item in r.get("changed_answers", []):
            counts[int(item[0])] += 1

    if not counts:
        make_empty_figure(out_dir / "unstable.png", "Concentration of changed test answers", "No changed answers recorded.")
        return

    sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vals = np.array([c for _, c in sorted_items], dtype=np.float64)
    total_changes = float(vals.sum())
    cum_share = np.cumsum(vals) / total_changes * 100.0
    ranks = np.arange(1, len(vals) + 1)
    n_runs = len(remove_runs)

    imgs = load_npz_images(ds, data_dir)

    fig = plt.figure(figsize=(9.2, 3.6))
    outer = GridSpec(1, 2, width_ratios=[1.1, 1.4], wspace=0.2, figure=fig)

    ax_curve = fig.add_subplot(outer[0])
    ax_curve.plot(ranks, cum_share, color=BLUE, linewidth=1.9, zorder=3)
    ax_curve.fill_between(ranks, 0, cum_share, color=BLUE, alpha=0.09, zorder=2)
    ax_curve.set_xlim(1, max(len(ranks), 2))
    ax_curve.set_ylim(0, 103)
    ax_curve.set_xlabel("Most often changed test images (ranked)")
    ax_curve.set_ylabel("Cumulative share of all changes (%)")
    ax_curve.set_title(f"Concentration across {n_runs} remove run{'s' if n_runs != 1 else ''}", loc="left", pad=8)
    style_axes(ax_curve, grid_axis="both")

    if len(ranks) >= 10:
        top10_share = float(cum_share[9])
        ax_curve.scatter([10], [top10_share], color=BLUE, s=26, zorder=4)
        ax_curve.annotate(
            f"Top 10: {top10_share:.0f}%",
            xy=(10, top10_share),
            xytext=(max(10 + len(ranks) * 0.08, 12), min(top10_share - 8, 86)),
            fontsize=8.3,
            color=TEXT_COLOR,
            arrowprops={"arrowstyle": "-", "color": MUTED_COLOR, "lw": 0.7},
        )

    right_gs = GridSpecFromSubplotSpec(2, 5, subplot_spec=outer[1], hspace=0.26, wspace=0.14)
    top10 = sorted_items[:10]
    for slot in range(10):
        ax = fig.add_subplot(right_gs[slot // 5, slot % 5])
        if slot < len(top10) and imgs is not None:
            t_idx, cnt = top10[slot]
            ax.imshow(imgs["x_test"][t_idx], cmap="gray_r", vmin=0, vmax=255)
            ax.set_xlabel(f"{cnt}/{n_runs}", fontsize=8.0, labelpad=3, color=TEXT_COLOR)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#dddddd")
                sp.set_linewidth(0.7)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Most often changed test images in remove runs ({dataset_title(ds)})",
        x=0.02,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    save_fig(fig, out_dir / "unstable.png")


def fmt_mean_sd(values, decimals=1):
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) > 1:
        sd = float(arr.std(ddof=1))
    else:
        sd = 0.0
    return f"{mean:.{decimals}f} +/- {sd:.{decimals}f}"


def write_report(records, main_steps, report_path):
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    main_recs = [r for r in records if int(r.get("steps", main_steps)) == main_steps]
    datasets = ordered_datasets(records)

    lines = [
        "# Experiment results",
        "",
        "Values are mean +/- standard deviation over available runs. Percentages are out of 10,000 test images.",
        "",
    ]

    lines.append(f"## Main conditions ({main_steps} steps)")
    lines.append("")
    if not main_recs:
        lines.append("No main condition runs found.")
        lines.append("")
    else:
        lines.append(
            "| Dataset | Condition | Runs | Changed (mean +/- sd) | Changed (median) | Base acc (%) | Twin acc (%) | Fixed (mean) | Broken (mean) | Unsure <0.5 (%) | Unsure <0.9 (%) | Rel weight dist (median) | Bit-identical |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        for ds in datasets:
            for cond in CONDITION_ORDER:
                recs = [r for r in main_recs if r["dataset"] == ds and r["condition"] == cond]
                if not recs:
                    continue
                changed = [r["n_changed"] for r in recs]
                base_acc = [r["base_acc"] * 100.0 for r in recs]
                twin_acc = [r["twin_acc"] * 100.0 for r in recs]
                fixed = [r["n_fixed"] for r in recs]
                broken = [r["n_broken"] for r in recs]
                u05 = [r["changed_unsure_05"] * 100.0 for r in recs]
                u09 = [r["changed_unsure_09"] * 100.0 for r in recs]
                rel_w = [r["rel_weight_dist_end"] for r in recs]
                same_cnt = sum(1 for r in recs if r.get("bit_identical"))
                lines.append(
                    f"| {dataset_title(ds)} | {CONDITION_LABELS[cond]} | {len(recs)} | "
                    f"{fmt_mean_sd(changed, 1)} | {float(np.median(changed)):.1f} | "
                    f"{fmt_mean_sd(base_acc, 2)} | {fmt_mean_sd(twin_acc, 2)} | "
                    f"{float(np.mean(fixed)):.1f} | {float(np.mean(broken)):.1f} | "
                    f"{float(np.mean(u05)):.1f} | {float(np.mean(u09)):.1f} | "
                    f"{float(np.median(rel_w)):.4f} | {same_cnt}/{len(recs)} |"
                )
        lines.append("")

    sweep_recs = matched_sweep([r for r in records if r["condition"] in ("remove", "bit")])
    step_values = sorted({int(r["steps"]) for r in sweep_recs})
    if len(step_values) > 1:
        lines.append("## Training length sweep (remove and bit)")
        lines.append("")
        lines.append(
            "| Dataset | Condition | Steps | Runs | Changed (mean +/- sd) | Base acc (%) | Twin acc (%) | Rel weight dist (median) |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for ds in datasets:
            for cond in ("remove", "bit"):
                for st in step_values:
                    recs = [
                        r
                        for r in sweep_recs
                        if r["dataset"] == ds and r["condition"] == cond and int(r["steps"]) == st
                    ]
                    if not recs:
                        continue
                    changed = [r["n_changed"] for r in recs]
                    base_acc = [r["base_acc"] * 100.0 for r in recs]
                    twin_acc = [r["twin_acc"] * 100.0 for r in recs]
                    rel_w = [r["rel_weight_dist_end"] for r in recs]
                    lines.append(
                        f"| {dataset_title(ds)} | {CONDITION_LABELS[cond]} | {st} | {len(recs)} | "
                        f"{fmt_mean_sd(changed, 1)} | {fmt_mean_sd(base_acc, 2)} | "
                        f"{fmt_mean_sd(twin_acc, 2)} | {float(np.median(rel_w)):.4f} |"
                    )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate figures and markdown report from twin results.")
    parser.add_argument("--results", default="results", help="Folder containing result JSON files.")
    parser.add_argument("--out", default="figures", help="Output folder for PNG figures.")
    parser.add_argument("--report", default="docs/results.md", help="Output path for markdown tables.")
    parser.add_argument("--data-dir", default=None, help="Optional path to dataset .npz files.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_style()
    records = load_results(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_steps = pick_main_steps(records)
    main_recs = [r for r in records if int(r.get("steps", main_steps)) == main_steps]

    plot_changed(main_recs, out_dir)
    plot_growth(main_recs, out_dir)
    plot_fixed_broken(main_recs, out_dir)
    plot_steps(records, out_dir)
    plot_flipped(main_recs, out_dir, args.data_dir)
    plot_unstable(main_recs, out_dir, args.data_dir)
    write_report(records, main_steps, args.report)


if __name__ == "__main__":
    main()
