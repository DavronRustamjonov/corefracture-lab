"""Binary foreground metrics, with explicit empty-mask behavior."""
from __future__ import annotations

import numpy as np


def confusion(prediction, target):
    prediction, target = np.asarray(prediction, bool), np.asarray(target, bool)
    return {
        "tp": int(np.sum(prediction & target)),
        "fp": int(np.sum(prediction & ~target)),
        "fn": int(np.sum(~prediction & target)),
        "tn": int(np.sum(~prediction & ~target)),
    }


def scores(counts):
    tp, fp, fn, tn = (int(counts[key]) for key in ("tp", "fp", "fn", "tn"))
    # Empty truth + empty prediction is a correct empty mask (Dice=IoU=1).
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0),
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "foreground_fraction": (tp + fn) / (tp + fp + fn + tn),
    }


def aggregate(rows):
    totals = {key: sum(int(r[key]) for r in rows) for key in ("tp", "fp", "fn", "tn")}
    return {**scores(totals), "counts": totals,
            "macro_dice": float(np.mean([r["dice"] for r in rows])),
            "macro_iou": float(np.mean([r["iou"] for r in rows]))}


def group_bootstrap(rows, repetitions=1000, seed=421):
    """Resample source groups, not correlated patches. Descriptive CI only."""
    names = sorted({r["group"] for r in rows})
    rng = np.random.default_rng(seed)
    grouped = {g: [r for r in rows if r["group"] == g] for g in names}
    values = {"dice": [], "iou": []}
    for _ in range(repetitions):
        sampled = rng.choice(names, len(names), replace=True)
        batch = [r for group in sampled for r in grouped[group]]
        metric = aggregate(batch)
        for key in values:
            values[key].append(metric[key])
    return {key: [float(x) for x in np.percentile(value, [2.5, 97.5])]
            for key, value in values.items()}
