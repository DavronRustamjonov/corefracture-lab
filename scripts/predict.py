#!/usr/bin/env python3
"""Reload a saved model and predict a fracture mask for a new image.

Example:
python scripts/predict.py --image your_core.jpg --model artifacts/models/model_a.pt --output output
Thresholding occurs at network resolution; the binary PNG is restored to the
original pixel dimensions with nearest-neighbor resizing, matching the web
demo. The network resolution remains fixed; enlarged masks are not subpixel
measurements.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image, ImageOps
import torch

from corefracture.experiment import load_trained_model, write_json
from corefracture.data import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", help="Checkpoint path; defaults to the validation-selected model")
    parser.add_argument("--output", default="output")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be strictly between0 and1")
    if args.model:
        model_path = Path(args.model)
    else:
        selection_path = ROOT / "artifacts/metrics/model_selection.json"
        if not selection_path.exists():
            parser.error("Run scripts/evaluate.py first or provide an explicit --model checkpoint.")
        selected = json.loads(selection_path.read_text())["selected_model"]
        model_path = ROOT / "artifacts/models" / f"{selected}.pt"
    model, checkpoint = load_trained_model(model_path)
    torch.set_num_threads(checkpoint["config"]["num_threads"])
    size = checkpoint["config"]["image_size"]
    original = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    resized = original.resize((size, size), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None]
    tick = time.perf_counter()
    with torch.inference_mode():
        probability = torch.sigmoid(model(x))[0, 0].numpy()
    seconds = time.perf_counter() - tick
    native_mask = Image.fromarray((probability >= args.threshold).astype(np.uint8) * 255)
    mask = np.asarray(native_mask.resize(original.size, Image.Resampling.NEAREST)) > 0
    overlay = np.array(original).astype(np.float32)
    overlay[mask] = 0.45 * overlay[mask] + 0.55 * np.array([240, 62, 78])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / f"{stem}_mask.png")
    Image.fromarray(overlay.astype(np.uint8)).save(output / f"{stem}_overlay.png")
    np.savez_compressed(output / f"{stem}_probability.npz", probability=probability)
    record = {"input": str(args.image), "model": checkpoint["model_id"], "threshold": args.threshold,
              "checkpoint_sha256": sha256(model_path),
              "network_resolution": [size, size], "original_size": list(original.size),
              "mask_resize": "Threshold at network resolution, then nearest-neighbor to original dimensions (same as web demo).",
              "fracture_pixel_fraction": float(mask.mean()), "forward_seconds": seconds,
              "note": "Area fraction is predicted image coverage, not physical crack width/porosity."}
    write_json(output / f"{stem}_prediction.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
