#!/usr/bin/env python3
"""Freeze model selection, evaluate held-out data, export and verify ONNX.

Run only after both models have completed training. The selected model is
written to model_selection.json before either model's test labels are scored.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from corefracture.data import FractureDataset, read_manifest, sha256, summarize_manifest
from corefracture.experiment import BCEDiceLoss, evaluate_loader, load_trained_model, seed_all, write_json
from corefracture.metrics import group_bootstrap, confusion, scores
from corefracture.models import MODEL_NAMES


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predict(model, tensor):
    with torch.inference_mode():
        return torch.sigmoid(model(tensor.unsqueeze(0)))[0, 0].cpu().numpy()


def timing(model, sample, warmup=10, repetitions=100):
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        for _ in range(repetitions):
            tick = time.perf_counter()
            model(sample)
            times.append(1000 * (time.perf_counter() - tick))
    return {"median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)), "warmup": warmup,
            "repetitions": repetitions, "batch_size": 1,
            "scope": "PyTorch CPU forward pass only; preprocessing and postprocessing excluded",
            "raw_ms": times}


def export_onnx(model, model_id, validation, output, size):
    import onnx
    import onnxruntime as ort
    path = output / f"{model_id}.onnx"
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(model, dummy, str(path), input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(path)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    checks = []
    for i in range(min(5, len(validation))):
        x, _, name = validation[i]
        batch = x.unsqueeze(0)
        with torch.inference_mode():
            expected = model(batch).numpy()
        actual = session.run(["logits"], {"image": batch.numpy()})[0]
        maximum = float(np.max(np.abs(expected - actual)))
        disagreement = int(np.sum((expected >= 0) != (actual >= 0)))
        checks.append({"sample_id": name, "max_abs_logit_difference": maximum,
                       "binary_disagreement_pixels": disagreement})
        if not np.allclose(expected, actual, atol=1e-4, rtol=1e-4):
            raise AssertionError(f"ONNX parity failed: {model_id}, sample {name}, max error {maximum}")
    return {"file": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": sha256(path), "opset": 17, "input_name": "image", "output_name": "logits",
            "input_shape": [1, 3, size, size], "output_shape": [1, 1, size, size],
            "atol": 1e-4, "rtol": 1e-4, "passed": True, "checks": checks}


def plot_history(metrics, figures):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for col, model_id in enumerate(MODEL_NAMES):
        with (metrics / f"{model_id}_history.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        epochs = [int(x["epoch"]) for x in rows]
        axes[0, col].plot(epochs, [float(x["train_loss"]) for x in rows], label="Train", color="#2354b4")
        axes[0, col].plot(epochs, [float(x["val_loss"]) for x in rows], label="Validation", color="#eb7e36")
        axes[0, col].set_title(MODEL_NAMES[model_id])
        axes[0, col].set_ylabel("BCE + Dice loss")
        axes[0, col].legend()
        axes[1, col].plot(epochs, [float(x["val_dice"]) for x in rows], label="Dice", color="#0b957a")
        axes[1, col].plot(epochs, [float(x["val_iou"]) for x in rows], label="IoU", color="#8b5cc7")
        axes[1, col].set_ylim(0, 1)
        axes[1, col].set_ylabel("Validation score")
        axes[1, col].legend()
        for ax in axes[:, col]:
            ax.grid(alpha=0.18)
            ax.set_xlabel("Epoch")
    fig.savefig(figures / "learning_curves.png", dpi=180)
    plt.close(fig)


def pick_diverse(rows, n=5):
    chosen, groups = [], set()
    for row in rows:
        if row["group"] not in groups:
            chosen.append(row)
            groups.add(row["group"])
        if len(chosen) == n:
            return chosen
    for row in rows:
        if row not in chosen:
            chosen.append(row)
        if len(chosen) == n:
            break
    return chosen


def save_examples(root, rows, config, models, selected, per_sample):
    figures = root / "artifacts/figures"
    demos = root / "artifacts/demo_examples"
    demos.mkdir(exist_ok=True, parents=True)
    size, threshold = config["image_size"], config["threshold"]
    train_rows = [r for r in rows if r["split"] == "train"]
    positive_train = [r for r in train_rows if int(r.get("positive_pixels", 0)) > 0]
    negative_train = [r for r in train_rows if int(r.get("positive_pixels", 0)) == 0]
    prepared = pick_diverse(positive_train, 3) + pick_diverse(negative_train, 2)
    if len(prepared) < 5:
        prepared = pick_diverse(train_rows)
    ds = FractureDataset(prepared, root, size)
    fig, axes = plt.subplots(len(prepared), 2, figsize=(6, 2.6 * len(prepared)), squeeze=False)
    for i in range(len(prepared)):
        x, y, name = ds[i]
        axes[i, 0].imshow(x.permute(1, 2, 0)); axes[i, 0].set_title(f"Train: {name}")
        axes[i, 1].imshow(y[0], cmap="gray", vmin=0, vmax=1); axes[i, 1].set_title("Binary fracture annotation")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(figures / "prepared_samples.png", dpi=160); plt.close(fig)

    ordered = sorted(per_sample[selected], key=lambda r: (r["dice"], r["id"]))
    # Show labelled positives and hard negatives, not only attractive successes.
    positive = [r for r in ordered if r["tp"] + r["fn"] > 0]
    empty = sorted([r for r in ordered if r["tp"] + r["fn"] == 0], key=lambda r: (r["fp"], r["id"]))
    chosen_ids = [positive[int(i)]["id"] for i in np.linspace(0, len(positive) - 1, min(3, len(positive)))]
    if empty:
        chosen_ids.extend([empty[-1]["id"], empty[0]["id"]])
    chosen_ids = list(dict.fromkeys(chosen_ids))
    for row in ordered:
        if len(chosen_ids) >= 5:
            break
        if row["id"] not in chosen_ids:
            chosen_ids.append(row["id"])
    test_rows = [next(r for r in rows if r["id"] == name) for name in chosen_ids]
    new_rows = pick_diverse([r for r in rows if r["split"] == "new"])
    examples, new_predictions = [], []
    for split, subset in (("test", test_rows), ("new", new_rows)):
        if not subset:
            continue
        data = FractureDataset(subset, root, size)
        labelled = all(r["mask"] for r in subset)
        columns = 4 if labelled else 3
        fig, axes = plt.subplots(len(subset), columns, figsize=(3 * columns, 2.8 * len(subset)), squeeze=False)
        for i, row in enumerate(subset):
            x, y, name = data[i]
            rgb = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            original_path = demos / f"{split}_{name}.png"
            mask_path = demos / f"{split}_{name}_truth.png"
            Image.fromarray(rgb).save(original_path)
            if labelled:
                Image.fromarray(y[0].numpy().astype(np.uint8) * 255).save(mask_path)
            axes[i, 0].imshow(rgb); axes[i, 0].set_title(f"{split}: {name}")
            offset = 2 if labelled else 1
            if labelled:
                axes[i, 1].imshow(y[0], cmap="gray", vmin=0, vmax=1); axes[i, 1].set_title("Ground truth")
            stored = {"id": name, "split": split, "group": row["group"]}
            for j, (model_id, model) in enumerate(models.items()):
                probability = predict(model, x)
                mask = probability >= threshold
                Image.fromarray(mask.astype(np.uint8) * 255).save(demos / f"{split}_{name}_{model_id}.png")
                np.savez_compressed(demos / f"{split}_{name}_{model_id}_probability.npz", probability=probability)
                axes[i, offset + j].imshow(mask, cmap="gray", vmin=0, vmax=1)
                axes[i, offset + j].set_title(MODEL_NAMES[model_id])
                stored[f"{model_id}_fracture_fraction"] = float(mask.mean())
                stored[f"{model_id}_mean_probability"] = float(probability.mean())
                if labelled:
                    metric = scores(confusion(mask, y[0].numpy() > 0))
                    stored[f"{model_id}_dice"] = metric["dice"]
                    stored[f"{model_id}_iou"] = metric["iou"]
            if split == "new":
                new_predictions.append(stored)
            examples.append({"id": f"{split}_{name}", "sample_id": name,
                             "label": f"CHA355 · {name}", "split": split, "group": row["group"],
                             "src": f"examples/{split}_{name}.png",
                             "mask": f"examples/{split}_{name}_truth.png" if labelled else None,
                             "source_url": row.get("source_url", ""),
                             "caption": "Validation-based model selection was frozen before this image was evaluated."})
        for ax in axes.flat:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(figures / f"{split}_predictions.png", dpi=160); plt.close(fig)
    write_json(demos / "examples.json", {"examples": examples,
               "note": "Test images show worst/median/best positive-mask Dice and two empty-mask cases (most/least false positives). New examples come from reserved groups and never influenced training/model selection."})
    write_csv(root / "artifacts/metrics/new_predictions.csv", new_predictions)
    write_json(root / "artifacts/metrics/figure_selection.json",
               {"prepared_ids": [r["id"] for r in prepared], "test_ids": chosen_ids,
                "prepared_selection": "Three fracture-positive and two fracture-negative training examples, with distinct inferred groups where available.",
                "test_selection": "Worst/median/best positive-mask Dice plus most/least false-positive empty-mask cases of the frozen selected model; visualization only.",
                "new_ids": [r["id"] for r in new_rows],
                "new_selection": "First five reserved examples with distinct groups where available."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    seed_all(config["seed"], config["num_threads"])
    rows = read_manifest(ROOT / config["manifest"], ROOT)
    artifacts, metrics = ROOT / "artifacts", ROOT / "artifacts/metrics"
    figures = artifacts / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    trained = {model_id: json.loads((metrics / f"{model_id}_training.json").read_text()) for model_id in MODEL_NAMES}
    if any(record["config"] != config for record in trained.values()):
        raise RuntimeError("Evaluation config differs from recorded training config; do not silently relabel an experiment.")
    selected = max(trained, key=lambda key: (trained[key]["best_validation_dice"], -trained[key]["best_validation_loss"]))
    selection = {"selected_model": selected, "selection_basis": config["selection_metric"],
                 "threshold": config["threshold"], "selection_utc": datetime.now(timezone.utc).isoformat(),
                 "test_evaluation_started": False,
                 "validation_dice": {key: value["best_validation_dice"] for key, value in trained.items()},
                 "manifest_sha256": sha256(ROOT / config["manifest"])}
    write_json(metrics / "model_selection.json", selection)
    print(f"Model selection frozen: {selected}; now evaluating held-out test data.", flush=True)
    datasets = {split: FractureDataset([r for r in rows if r["split"] == split], ROOT, config["image_size"])
                for split in ("val", "test")}
    groups = {r["id"]: r["group"] for r in rows}
    models, summaries, per_sample, parity = {}, [], {}, {}
    for model_id in MODEL_NAMES:
        model, checkpoint = load_trained_model(artifacts / "models" / f"{model_id}.pt")
        if checkpoint["manifest_sha256"] != selection["manifest_sha256"]:
            raise RuntimeError("The data manifest changed since training. Evaluation refused.")
        models[model_id] = model
        criterion = BCEDiceLoss(checkpoint["positive_weight"])
        scores_by_split = {}
        for split, data in datasets.items():
            loader = DataLoader(data, batch_size=config["batch_size"], shuffle=False)
            scores_by_split[split], details = evaluate_loader(model, loader, criterion, config["threshold"], groups)
            write_csv(metrics / f"{model_id}_{split}_per_sample.csv", details)
            if split == "test":
                per_sample[model_id] = details
                scores_by_split[split]["group_bootstrap_95pct"] = group_bootstrap(details)
                positive = [r for r in details if r["tp"] + r["fn"] > 0]
                empty = [r for r in details if r["tp"] + r["fn"] == 0]
                scores_by_split[split]["positive_images"] = len(positive)
                scores_by_split[split]["empty_images"] = len(empty)
                scores_by_split[split]["empty_images_with_false_positive"] = sum(r["fp"] > 0 for r in empty)
                scores_by_split[split]["positive_macro_dice"] = float(np.mean([r["dice"] for r in positive]))
                scores_by_split[split]["positive_macro_iou"] = float(np.mean([r["iou"] for r in positive]))
        sample = datasets["test"][0][0].unsqueeze(0)
        latency = timing(model, sample)
        write_json(metrics / f"{model_id}_latency.json", latency)
        parity[model_id] = export_onnx(model, model_id, datasets["val"], artifacts / "models", config["image_size"])
        record = {"id": model_id, "name": MODEL_NAMES[model_id],
                  "parameters": trained[model_id]["parameters"],
                  "model_size_mb": parity[model_id]["bytes"] / 1_000_000,
                  "weights_size_mb": trained[model_id]["checkpoint_bytes"] / 1_000_000,
                  "model_size_format": "ONNX, decimal megabytes",
                  "train_time_seconds": trained[model_id]["train_time_seconds"],
                  "training_time_scope": "Optimization epochs including validation/checkpoint writes; initial dataset loading excluded.",
                  "inference_ms": latency["median_ms"], "inference_p95_ms": latency["p95_ms"],
                  "best_epoch": trained[model_id]["best_epoch"], "test": scores_by_split["test"],
                  "validation": scores_by_split["val"], "checkpoint_sha256": trained[model_id]["checkpoint_sha256"],
                  "onnx_sha256": parity[model_id]["sha256"]}
        summaries.append(record)
        print(f"{model_id}: test Dice={record['test']['dice']:.4f}, IoU={record['test']['iou']:.4f}, "
              f"median latency={record['inference_ms']:.2f} ms", flush=True)
    splits = summarize_manifest(rows)
    dataset_meta_path = ROOT / "data/dataset_metadata.json"
    dataset_meta = json.loads(dataset_meta_path.read_text()) if dataset_meta_path.exists() else {}
    foreground_fraction = summaries[0]["test"]["foreground_fraction"]
    background_baseline = {"description": "Predict every pixel as background; no learned parameters.",
                           "dice": 0.0, "iou": 0.0, "recall": 0.0,
                           "accuracy": 1 - foreground_fraction,
                           "explanation": "High pixel accuracy alone is misleading because fracture pixels are rare."}
    summary = {"experiment_id": config["experiment_id"], "config": config,
               "dataset": {"name": dataset_meta.get("name", "CHA355 binary fracture subset"),
                           "train": splits["train"]["samples"], "validation": splits["val"]["samples"],
                           "test": splits["test"]["samples"], "new": splits["new"]["samples"],
                           "source_url": dataset_meta.get("source_url", "https://github.com/zyng886/MFAPNet"),
                           "note": "Binary target: red open fractures plus yellow filled fractures. Source borehole identifiers are not provided; see provenance and split audit."},
               "splits": splits, "selected_model": selected, "selection_basis": config["selection_metric"],
               "models": summaries, "background_baseline": background_baseline,
               "evaluation": {"threshold": config["threshold"], "aggregation": "micro",
                           "resolution": [config["image_size"], config["image_size"]],
                           "secondary_metrics": "Per-image macro Dice/IoU and source-group bootstrap 95% intervals",
                           "latency_scope": "100 CPU forward passes after10 warmups; batch1; excludes preprocessing/postprocessing",
                           "completed_utc": datetime.now(timezone.utc).isoformat()},
               "environment": trained["model_a"]["environment"],
               "notes": [config["assumptions"], "Both models start from random weights; no pretrained model is used.",
                         "All checkpoint/model selection used validation only. Test results were calculated after selection was frozen.",
                         "One fixed seed and32epochs per architecture do not establish convergence or statistically significant superiority.",
                         "Bootstrap intervals describe resampling of inferred overlapping-view groups, not independent boreholes.",
                         "Five reserved new images are positive examples from the same published corpus, not unbiased external validation.",
                         "Original borehole/specimen identities are unavailable. Visual grouping reduces observed overlap but cannot prove borehole-level independence.",
                         "Resizing to256×256 can remove very thin fractures. Reported metrics apply at this resolution, not native physical crack widths.",
                         "This is an educational research prototype, not a validated geotechnical measurement or safety tool."]}
    write_json(metrics / "experiment_summary.json", summary)
    write_json(metrics / "onnx_parity.json", parity)
    write_csv(metrics / "comparison.csv", [
        {"model": r["name"], "parameters": r["parameters"], "best_epoch": r["best_epoch"],
         "validation_dice": r["validation"]["dice"], "test_dice": r["test"]["dice"],
         "test_iou": r["test"]["iou"], "test_precision": r["test"]["precision"],
         "test_recall": r["test"]["recall"], "train_seconds": r["train_time_seconds"],
         "inference_ms": r["inference_ms"], "onnx_mb": r["model_size_mb"]}
        for r in summaries])
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    names = ["Dice", "IoU", "Precision", "Recall"]
    x = np.arange(len(names))
    for i, record in enumerate(summaries):
        bars = ax.bar(x + (i - 0.5) * 0.34, [record["test"][k.lower()] for k in names],
                      0.34, label=record["name"], color=("#3567b7", "#139b83")[i])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, names); ax.set_ylim(0, 1); ax.set_ylabel("Held-out test score (micro)")
    ax.set_title("Same test set · fixed threshold0.5 ·256×256 evaluation")
    ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.15)
    fig.savefig(figures / "model_comparison.png", dpi=180); plt.close(fig)
    plot_history(metrics, figures)
    save_examples(ROOT, rows, config, models, selected, per_sample)
    print("Evaluation, figures, demo examples and ONNX parity checks completed.", flush=True)


if __name__ == "__main__":
    main()
