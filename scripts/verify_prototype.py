#!/usr/bin/env python3
"""Run the real command-line prototype on five reserved new examples.

Reloads the validation-selected checkpoint in a fresh process for every case.
Verifies output dimensions, binary PNG encoding, finite probabilities and
consistency with the chosen model. Source-image overlays stay temporary.
"""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corefracture.experiment import write_json


def main():
    selection = json.loads((ROOT / "artifacts/metrics/model_selection.json").read_text())
    with (ROOT / "data/manifest.csv").open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "new"]
    if len(rows) < 5 or len({row["group"] for row in rows}) < 5:
        raise RuntimeError("Five distinct reserved groups are required for this functional check.")
    cases = []
    with tempfile.TemporaryDirectory(prefix="corefracture-prototype-") as directory:
        output = Path(directory)
        for row in rows[:5]:
            tick = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, str(ROOT / "scripts/predict.py"), "--image", str(ROOT / row["image"]),
                 "--output", str(output)], cwd=ROOT, check=True, capture_output=True, text=True)
            elapsed = time.perf_counter() - tick
            record = json.loads(completed.stdout)
            if record["model"] != selection["selected_model"]:
                raise AssertionError("Prototype reloaded a model different from validation selection.")
            stem = Path(row["image"]).stem
            mask_path = output / f"{stem}_mask.png"
            with Image.open(mask_path) as mask:
                binary = np.asarray(mask)
                with Image.open(ROOT / row["image"]) as original:
                    original_size = ImageOps.exif_transpose(original).size
                if mask.size != original_size:
                    raise AssertionError("Output mask dimensions differ from the oriented source image.")
                if not set(np.unique(binary)).issubset({0, 255}):
                    raise AssertionError("Mask PNG is not binary0/255.")
            probability = np.load(output / f"{stem}_probability.npz")["probability"]
            if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
                raise AssertionError("Probability map is invalid.")
            expected = Image.fromarray((probability >= record["threshold"]).astype(np.uint8) * 255)
            expected = np.asarray(expected.resize(original_size, Image.Resampling.NEAREST))
            if not np.array_equal(binary, expected):
                raise AssertionError("CLI mask does not match the threshold-then-nearest web export contract.")
            cases.append({"id": row["id"], "group": row["group"], "model": record["model"],
                          "checkpoint_sha256": record["checkpoint_sha256"],
                          "passed": True, "output_width": original_size[0], "output_height": original_size[1],
                          "predicted_fracture_fraction": record["fracture_pixel_fraction"],
                          "forward_seconds": record["forward_seconds"],
                          "cli_end_to_end_seconds": elapsed,
                          "mask_png_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest()})
            print(f"PASS {row['id']} · {record['model']} · {original_size} · "
                  f"predicted coverage {record['fracture_pixel_fraction']:.4%}", flush=True)
    result = {"passed": True, "selected_model": selection["selected_model"], "n_cases": len(cases),
              "cases": cases, "scope": "Actual CLI processes reloaded the selected checkpoint and produced masks, overlays and probability arrays.",
              "postprocessing_verified": "Threshold at network resolution, then nearest-neighbor binary resize, matching the web demo contract.",
              "limitation": "The five positive images were reserved from the same corpus; this is a functional check, not independent external validation."}
    write_json(ROOT / "artifacts/metrics/prototype_validation.json", result)


if __name__ == "__main__":
    main()
