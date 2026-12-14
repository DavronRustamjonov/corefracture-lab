#!/usr/bin/env python3
"""Render report-only monochrome figures from frozen experiment evidence.

This script does not load model weights, run inference/training, recompute any
metrics, alter the public website, or replace the original coloured figures.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
METRICS = ROOT / "artifacts/metrics"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_font():
    for family in ("Liberation Serif", "Times New Roman", "DejaVu Serif"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
            return family
        except ValueError:
            pass
    raise RuntimeError("A serif font is required for the formal report figures.")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=240, facecolor="white", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def learning_curves(architectures):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    series_checks = []
    for col, (model_id, architecture) in enumerate(architectures.items()):
        with (METRICS / f"{model_id}_history.csv").open(newline="") as handle:
            records = list(csv.DictReader(handle))
        epochs = np.asarray([int(row["epoch"]) for row in records])
        for row_index, keys, labels, ylabel in (
            (0, ("train_loss", "val_loss"), ("Train", "Validation"), "BCE + Dice loss"),
            (1, ("val_dice", "val_iou"), ("Dice", "IoU"), "Validation score"),
        ):
            ax = axes[row_index, col]
            for index, (key, label) in enumerate(zip(keys, labels)):
                values = np.asarray([float(row[key]) for row in records])
                line, = ax.plot(
                    epochs, values,
                    label=label,
                    color="black" if index == 0 else "0.35",
                    linestyle="-" if index == 0 else (0, (5, 3)),
                    marker="o" if index == 0 else "s",
                    markersize=3.2,
                    markerfacecolor="white",
                    markeredgewidth=0.7,
                    linewidth=1.25,
                    markevery=4,
                )
                matches = np.array_equal(line.get_xdata(), epochs) and np.array_equal(line.get_ydata(), values)
                if not matches:
                    raise AssertionError(f"Plotted values changed: {model_id}/{key}")
                series_checks.append({"model": model_id, "series": key, "points": len(values),
                                      "matches_source_csv": bool(matches)})
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(True, color="0.85", linestyle=":", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.legend(frameon=True, facecolor="white", edgecolor="0.55", framealpha=1,
                      fancybox=False, fontsize=10, handlelength=3.2)
            for spine in ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(0.7)
            ax.tick_params(color="black", labelcolor="black", width=0.7)
        axes[0, col].set_title(architecture["name"], fontsize=13, color="black", pad=9)
        axes[1, col].set_ylim(0, 1)
    save(fig, "learning_curves")
    return series_checks


def architecture_diagram(model_id, architecture, threshold):
    size = architecture["input"][2]
    widths = architecture["encoder_channels"]
    fig, ax = plt.subplots(figsize=(10.5, 7))
    ax.set_xlim(-0.5, 9.7)
    ax.set_ylim(-0.8, 7)
    ax.axis("off")
    ax.set_title(f"{architecture['name']} · {architecture['parameters']:,} trainable parameters",
                 fontsize=15, color="black", pad=18)
    displayed_shapes = []

    def box(x, y, title, detail):
        patch = FancyBboxPatch((x, y), 2.55, 0.88, boxstyle="round,pad=0.10",
                               edgecolor="black", facecolor="white", linewidth=0.9)
        ax.add_patch(patch)
        ax.text(x + 1.275, y + 0.58, title, ha="center", va="center", fontsize=11,
                weight="bold", color="black")
        ax.text(x + 1.275, y + 0.24, detail, ha="center", va="center", fontsize=10.5,
                color="black")

    def arrow(a, b, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                    linewidth=1.0, color="black",
                                    linestyle=(0, (4, 3)) if dashed else "-"))

    for i in range(3):
        y = 5.5 - i * 1.7
        scale = size // 2**i
        detail = f"{scale} × {scale} × {widths[i]}"
        box(0, y, f"Encoder {i+1}", detail)
        box(6.5, y, f"Decoder {i+1}", detail)
        displayed_shapes.append({"encoder": i + 1, "decoder": i + 1,
                                 "shape_hwc": [scale, scale, widths[i]]})
        arrow((2.7, y + 0.45), (6.35, y + 0.45), dashed=True)
        label = "attention + concat" if model_id == "model_b" else "skip concat"
        ax.text(4.5, y + 0.60, label, ha="center", fontsize=9.5, color="black")
        if i < 2:
            arrow((1.27, y - 0.12), (1.27, y - 0.65))
            arrow((7.77, y - 0.65), (7.77, y - 0.12))
    bottleneck_shape = [size // 8, size // 8, widths[3]]
    box(3.25, 0.3, "Bottleneck", f"{size//8} × {size//8} × {widths[3]}")
    arrow((1.27, 1.95), (3.1, 0.75))
    arrow((5.95, 0.75), (7.77, 1.95))
    ax.text(1.27, 6.7, f"RGB input: {size} × {size} ×3", ha="center", fontsize=10.5, color="black")
    arrow((1.27, 6.55), (1.27, 6.5))
    ax.text(7.77, 6.7, "1×1 head → sigmoid → binary mask", ha="center", fontsize=10.5, color="black")
    ax.text(4.5, -0.55,
            f"Down: max pool 2×2    •    Up: bilinear 2×    •    Threshold: {threshold:g}",
            ha="center", fontsize=10.5, color="black")
    save(fig, f"{model_id}_architecture")
    return {"model": model_id, "parameters": architecture["parameters"],
            "input_bchw": architecture["input"], "output_bchw": architecture["output"],
            "stages": displayed_shapes, "bottleneck_hwc": bottleneck_shape,
            "values_source": "artifacts/metrics/model_architectures.json"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [METRICS / "model_architectures.json", METRICS / "experiment_summary.json",
                 ROOT / "configs/experiment.json"]
    protected += [METRICS / f"{mid}_history.csv" for mid in ("model_a", "model_b")]
    protected += [ROOT / "artifacts/models" / f"{mid}.{suffix}"
                  for mid in ("model_a", "model_b") for suffix in ("pt", "onnx")]
    before = {str(path.relative_to(ROOT)): sha(path) for path in protected}
    architectures = json.loads((METRICS / "model_architectures.json").read_text())
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    family = select_font()
    plt.rcParams.update({"font.family": "serif", "font.serif": [family], "font.size": 11,
                         "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
                         "xtick.color": "black", "ytick.color": "black", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white",
                         "svg.fonttype": "none"})
    series = learning_curves(architectures)
    shapes = [architecture_diagram(mid, data, config["threshold"])
              for mid, data in architectures.items()]
    rendered = []
    for name in ("learning_curves", "model_a_architecture", "model_b_architecture"):
        path = OUT / f"{name}.png"
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
            neutral = bool(np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and
                           np.array_equal(rgb[:, :, 1], rgb[:, :, 2]))
            if not neutral:
                raise AssertionError(f"Non-neutral colour found in {path.name}")
            rendered.append({"file": str(path.relative_to(ROOT)), "size_pixels": list(image.size),
                             "neutral_grayscale_rgb": neutral, "sha256": sha(path)})
    after = {str(path.relative_to(ROOT)): sha(path) for path in protected}
    if before != after:
        raise AssertionError("An existing protected experiment file changed while rendering report assets.")
    record = {"purpose": "Report-only formal monochrome rendering; no model runs or metric recomputation.",
              "font_family": family, "source_hashes": before, "source_hashes_unchanged": True,
              "all_256_plotted_values_match_frozen_csv": all(s["matches_source_csv"] for s in series),
              "series": series, "architecture_shapes": shapes, "outputs": rendered,
              "comparison_plot": "Not rendered: the report does not embed model_comparison.png.",
              "line_styles": "Train/Dice: black solid circle; Validation/IoU: dark-gray dashed square; all legend text black.",
              "diagram_styles": "Black serif labels, unfilled white boxes with black outlines, solid flow arrows and dashed skip arrows."}
    (OUT / "render_verification.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"font": family, "plotted_values": sum(s["points"] for s in series),
                      "source_hashes_unchanged": True, "outputs": rendered}, indent=2))


if __name__ == "__main__":
    main()
