#!/usr/bin/env python3
"""Train one or both models using training/validation data only.

python scripts/train.py --model both --config configs/experiment.json
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corefracture.experiment import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--model", choices=["model_a", "model_b", "both"], default="both")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    for model_id in (["model_a", "model_b"] if args.model == "both" else [args.model]):
        train_model(ROOT, config, model_id)


if __name__ == "__main__":
    main()
