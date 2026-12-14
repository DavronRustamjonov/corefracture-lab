"""Training/evaluation helpers. No test set is consulted during training."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import FractureDataset, read_manifest, sha256, summarize_manifest
from .metrics import aggregate, confusion, scores
from .models import MODEL_NAMES, build_model, parameter_count


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_all(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def environment():
    versions = {}
    for package in ("torch", "numpy", "Pillow", "matplotlib", "onnx", "onnxruntime"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": cpu, "device": "cpu", "cuda_available": torch.cuda.is_available(),
            "versions": versions}


class BCEDiceLoss(nn.Module):
    def __init__(self, positive_weight):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(positive_weight)]))

    def forward(self, logits, target):
        probability = torch.sigmoid(logits)
        intersection = (probability * target).sum((1, 2, 3))
        dice = (2 * intersection + 1.0) / (probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1.0)
        return 0.5 * self.bce(logits, target) + 0.5 * (1 - dice.mean())


def positive_weight_from_train(dataset, cap):
    pixels, positives = 0, 0
    for _, mask in dataset.cache:
        data = np.asarray(mask) > 0
        pixels += data.size
        positives += int(data.sum())
    if not positives:
        raise ValueError("No fracture pixels exist in the training subset.")
    return min((pixels - positives) / positives, cap), {"pixels": pixels, "fracture_pixels": positives,
                                                        "foreground_fraction": positives / pixels}


def evaluate_loader(model, loader, criterion=None, threshold=0.5, group_by_id=None):
    model.eval()
    values, total_loss, count = [], 0.0, 0
    with torch.inference_mode():
        for x, y, names in loader:
            logits = model(x)
            if criterion is not None:
                total_loss += float(criterion(logits, y).item()) * len(x)
            predictions = (torch.sigmoid(logits) >= threshold).cpu().numpy()
            truth = y.cpu().numpy() > 0
            for i, name in enumerate(names):
                counts = confusion(predictions[i], truth[i])
                values.append({"id": name, "group": group_by_id[name] if group_by_id else name,
                               **counts, **scores(counts)})
            count += len(x)
    result = aggregate(values)
    if criterion is not None:
        result["loss"] = total_loss / count
    return result, values


def train_model(root, config, model_id):
    root = Path(root)
    seed_all(config["seed"], config["num_threads"])
    rows = read_manifest(root / config["manifest"], root)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    training = FractureDataset(train_rows, root, config["image_size"], augment=True)
    validation = FractureDataset(val_rows, root, config["image_size"])
    positive_weight, train_pixels = positive_weight_from_train(training, config["positive_weight_cap"])
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(training, batch_size=config["batch_size"], shuffle=True,
                        generator=generator, num_workers=config["num_workers"])
    val_loader = DataLoader(validation, batch_size=config["batch_size"], shuffle=False,
                           num_workers=config["num_workers"])
    model = build_model(model_id, config["base_channels"])
    criterion = BCEDiceLoss(positive_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    out = root / "artifacts"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "models" / f"{model_id}.pt"
    history_path = out / "metrics" / f"{model_id}_history.csv"
    history = []
    best_score, best_loss, best_epoch = -1.0, float("inf"), 0
    start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    groups = {r["id"]: r["group"] for r in rows}
    print(f"START {model_id} ({MODEL_NAMES[model_id]}): train={len(training)}, val={len(validation)}, "
          f"params={parameter_count(model)}, positive_weight={positive_weight:.4f}", flush=True)
    fields = ["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "learning_rate", "epoch_seconds"]
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for epoch in range(1, config["epochs"] + 1):
            # Same augmentation RNG seed per epoch for both model experiments.
            torch.manual_seed(config["seed"] + epoch)
            tick = time.perf_counter()
            model.train()
            loss_sum, n = 0.0, 0
            for x, y, _ in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item()) * len(x)
                n += len(x)
            val, _ = evaluate_loader(model, val_loader, criterion, config["threshold"], groups)
            record = {"epoch": epoch, "train_loss": loss_sum / n, "val_loss": val["loss"],
                      "val_dice": val["dice"], "val_iou": val["iou"],
                      "learning_rate": optimizer.param_groups[0]["lr"],
                      "epoch_seconds": time.perf_counter() - tick}
            history.append(record)
            writer.writerow(record)
            handle.flush()
            improved = val["dice"] > best_score or (val["dice"] == best_score and val["loss"] < best_loss)
            if improved:
                best_score, best_loss, best_epoch = val["dice"], val["loss"], epoch
                torch.save({"model_id": model_id, "model_name": MODEL_NAMES[model_id],
                            "config": config, "state_dict": model.state_dict(),
                            "epoch": epoch, "validation": val, "positive_weight": positive_weight,
                            "manifest_sha256": sha256(root / config["manifest"])}, checkpoint_path)
            print(f"{model_id} epoch {epoch:02d}/{config['epochs']}: train_loss={record['train_loss']:.5f} "
                  f"val_loss={record['val_loss']:.5f} val_Dice={val['dice']:.4f} val_IoU={val['iou']:.4f} "
                  f"{record['epoch_seconds']:.1f}s {'*' if improved else ''}", flush=True)
    result = {"id": model_id, "name": MODEL_NAMES[model_id], "config": config,
              "started_utc": started_utc, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "parameters": parameter_count(model), "train_time_seconds": time.perf_counter() - start,
              "best_epoch": best_epoch, "best_validation_dice": best_score,
              "best_validation_loss": best_loss, "positive_weight": positive_weight,
              "train_pixel_statistics": train_pixels, "checkpoint_path": str(checkpoint_path.relative_to(root)),
              "checkpoint_bytes": checkpoint_path.stat().st_size, "checkpoint_sha256": sha256(checkpoint_path),
              "manifest_sha256": sha256(root / config["manifest"]), "splits": summarize_manifest(rows),
              "environment": environment(), "pretrained": False,
              "test_set_used_during_training": False}
    write_json(out / "metrics" / f"{model_id}_training.json", result)
    return result


def load_trained_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_id"], checkpoint["config"]["base_channels"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint
