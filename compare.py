"""Compare each change with the one-pixel change, using the saved results.

The same five networks and the same photos were used for every change, so the
runs are compared in pairs. The three pairs of one network are averaged first,
because they are not independent. The interval is a 95% t interval over the
five networks.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

T_95_DF4 = 2.7764  # t value for a 95% interval with 5 networks
NAMES = {
    "remove": "One photo replaced",
    "label": "One label wrong",
    "bit": "One starting weight",
    "order": "Two photos swapped",
}


def load_counts(results_dir="results", steps=2000):
    counts = defaultdict(dict)
    for path in sorted(Path(results_dir).glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["steps"] == steps:
            key = (run["seed"], run["picture_slot"])
            counts[run["dataset"], run["condition"]][key] = run["n_changed"]
    return counts


def paired_difference(runs, reference):
    if set(runs) != set(reference):
        raise ValueError("The two changes do not have the same runs")
    per_network = defaultdict(list)
    for key in runs:
        per_network[key[0]].append(runs[key] - reference[key])
    means = np.array([np.mean(v) for v in per_network.values()])
    if len(means) != 5:
        raise ValueError("The t value is for 5 networks")
    half = T_95_DF4 * means.std(ddof=1) / np.sqrt(len(means))
    return means.mean(), means.mean() - half, means.mean() + half


if __name__ == "__main__":
    counts = load_counts()
    print("Changed answers compared to the one-pixel change")
    for dataset in ("mnist", "fashion"):
        for condition, name in NAMES.items():
            mean, low, high = paired_difference(
                counts[dataset, condition], counts[dataset, "pixel"]
            )
            print(f"{dataset:8} {name:20} {mean:+6.1f}  (95% interval {low:+.1f} to {high:+.1f})")
