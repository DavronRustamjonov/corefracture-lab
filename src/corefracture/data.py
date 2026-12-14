"""Manifest validation and leakage-aware dataset loading.

Manifest columns: id,image,mask,group,split. Paths are relative to the project
root. split is train/val/test/new. An optional source_url documents provenance.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import torch
from torch.utils.data import Dataset


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path, project_root: Path, verify_files: bool = True):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"id", "image", "mask", "group", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain {sorted(required)} and at least one row")
    groups, identifiers, content_splits = defaultdict(set), set(), defaultdict(set)
    errors = []
    for row in rows:
        if row["id"] in identifiers:
            errors.append(f"Repeated id: {row['id']}")
        identifiers.add(row["id"])
        if row["split"] == "validation":
            row["split"] = "val"
        if row["split"] not in {"train", "val", "test", "new"}:
            errors.append(f"Unsupported split: {row['split']}")
        if not row["group"]:
            errors.append(f"Empty source group: {row['id']}")
        groups[row["group"]].add(row["split"])
        if verify_files:
            image = project_root / row["image"]
            mask = project_root / row["mask"] if row["mask"] else None
            if not image.is_file():
                errors.append(f"Missing image: {image}")
            else:
                content_splits[sha256(image)].add(row["split"])
            if row["split"] != "new" and (mask is None or not mask.is_file()):
                errors.append(f"Missing labelled mask: {row['id']}")
            elif mask is not None and not mask.is_file():
                errors.append(f"Missing new-sample mask: {row['id']}")
    errors.extend(f"SOURCE LEAKAGE: {g} appears in {sorted(s)}" for g, s in groups.items() if len(s) > 1)
    errors.extend(f"DUPLICATE LEAKAGE: identical image in {sorted(s)}" for s in content_splits.values() if len(s) > 1)
    if errors:
        raise ValueError("\n".join(errors[:30]))
    for split in ("train", "val", "test"):
        if not any(row["split"] == split for row in rows):
            raise ValueError(f"Required split {split} is empty")
    return rows


class FractureDataset(Dataset):
    def __init__(self, rows, project_root, size=128, augment=False, cache=True):
        self.rows = list(rows)
        self.root = Path(project_root)
        self.size = int(size)
        self.augment = bool(augment)
        self.cache = [self._read(r) for r in self.rows] if cache else None

    def _read(self, row):
        with Image.open(self.root / row["image"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR)
        if row["mask"]:
            with Image.open(self.root / row["mask"]) as raw:
                mask = ImageOps.exif_transpose(raw).convert("L").resize(
                    (self.size, self.size), Image.Resampling.NEAREST)
                mask = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255)
        else:
            mask = Image.new("L", (self.size, self.size))
        return image, mask

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, mask = self.cache[index] if self.cache is not None else self._read(self.rows[index])
        if self.augment:
            # torch RNG is seeded in the training script; masks share geometry.
            turns = int(torch.randint(0, 4, ()).item())
            if turns:
                method = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                          Image.Transpose.ROTATE_270)[turns]
                image, mask = image.transpose(method), mask.transpose(method)
            if torch.rand(()).item() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if torch.rand(()).item() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            brightness = 0.85 + 0.30 * torch.rand(()).item()
            image = ImageEnhance.Brightness(image).enhance(brightness)
        x = torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        y = torch.from_numpy((np.array(mask) > 0).astype(np.float32)[None])
        return x, y, self.rows[index]["id"]


def summarize_manifest(rows):
    result = {}
    for split in ("train", "val", "test", "new"):
        part = [r for r in rows if r["split"] == split]
        result[split] = {"samples": len(part), "groups": sorted({r["group"] for r in part})}
    return result
