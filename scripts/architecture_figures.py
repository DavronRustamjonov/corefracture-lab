#!/usr/bin/env python3
"""Export exact compact-network stage diagrams and parameter summaries."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch
from corefracture.models import build_model, MODEL_NAMES, parameter_count
from corefracture.experiment import write_json


def main():
    cfg = json.loads((ROOT / "configs/experiment.json").read_text())
    size, base = cfg["image_size"], cfg["base_channels"]
    out = ROOT / "artifacts/figures"
    out.mkdir(exist_ok=True, parents=True)
    architecture = {}
    for model_id, name in MODEL_NAMES.items():
        model = build_model(model_id, base)
        widths = [base * 2**i for i in range(4)]
        architecture[model_id] = {"name": name, "parameters": parameter_count(model),
                                 "input": [1, 3, size, size], "output": [1, 1, size, size],
                                 "block": "two3x3conv+BN+ReLU" if model_id == "model_a" else "residual2conv block + learned1x1projection",
                                 "encoder_channels": widths, "decoder_channels": widths[-2::-1],
                                 "downsampling": "2x2max pool", "upsampling": "bilinear2x, align_corners=False",
                                 "skip_connections": "concatenation" if model_id == "model_a" else "attention gated concatenation",
                                 "output_activation": "single-channel logits; sigmoid for probability"}
        fig, ax = plt.subplots(figsize=(10.5, 7))
        ax.set_xlim(-0.5, 9.7); ax.set_ylim(-0.8, 7); ax.axis("off")
        ax.set_title(f"{name} · {parameter_count(model):,} trainable parameters", fontsize=16, pad=18)
        def box(x, y, title, detail, color):
            patch = FancyBboxPatch((x, y), 2.55, 0.88, boxstyle="round,pad=0.10", ec=color, fc=color+"18", lw=1.5)
            ax.add_patch(patch)
            ax.text(x+1.275, y+0.58, title, ha="center", va="center", fontsize=11, weight="bold", color="#172033")
            ax.text(x+1.275, y+0.24, detail, ha="center", va="center", fontsize=10, color="#384761")
        def arrow(a, b, color="#65758b", style="-|>"):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, lw=1.5, color=color))
        for i in range(3):
            y = 5.5 - i*1.7
            scale = size // (2**i)
            box(0, y, f"Encoder {i+1}", f"{scale} × {scale} × {widths[i]}", "#3167b1")
            box(6.5, y, f"Decoder {i+1}", f"{scale} × {scale} × {widths[i]}", "#0d947d")
            arrow((2.7,y+0.45),(6.35,y+0.45),"#9a6abd")
            text = "attention + concat" if model_id == "model_b" else "skip concat"
            ax.text(4.5,y+0.60,text,ha="center",fontsize=9,color="#8455a8")
            if i < 2:
                arrow((1.27,y-0.12),(1.27,y-0.65))
                arrow((7.77,y-0.65),(7.77,y-0.12))
        box(3.25,0.3,"Bottleneck",f"{size//8} × {size//8} × {widths[3]}","#b07825")
        arrow((1.27,1.95),(3.1,0.75))
        arrow((5.95,0.75),(7.77,1.95))
        ax.text(1.27,6.7,f"RGB input: {size} × {size} ×3",ha="center",fontsize=10)
        arrow((1.27,6.55),(1.27,6.5))
        ax.text(7.77,6.7,"1×1 head → sigmoid → binary mask",ha="center",fontsize=10)
        ax.text(4.5,-0.55,"Down: max pool 2×2    •    Up: bilinear 2×    •    Threshold: 0.5",ha="center",fontsize=10)
        fig.savefig(out / f"{model_id}_architecture.png", dpi=180, bbox_inches="tight")
        fig.savefig(out / f"{model_id}_architecture.svg", bbox_inches="tight")
        plt.close(fig)
    write_json(ROOT / "artifacts/metrics/model_architectures.json", architecture)


if __name__ == "__main__":
    main()
