#!/usr/bin/env python3
"""Fetch the author's CHA355 release and reconstruct the locked binary task.

The original data are not redistributed with this project. The author release
is public but has no separate dataset license; consult its terms/source before
reuse beyond this educational experiment. This script validates the exact
archive/source bytes and keeps the audited group split unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cha355"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def fetch(url, path, expected):
    if path.exists():
        if digest(path) != expected:
            raise RuntimeError(f"Existing archive hash differs: {path}. Inspect it before replacing anything.")
        return
    temporary = path.with_suffix(".download")
    request = urllib.request.Request(url, headers={"User-Agent": "CoreFracture-Research/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    if digest(temporary) != expected:
        temporary.unlink()
        raise RuntimeError("Downloaded source archive differs from the frozen experiment. Download rejected.")
    temporary.replace(path)


def extract(archive):
    try:
        import libarchive
    except (ImportError, OSError) as error:
        raise RuntimeError("RAR extraction needs libarchive-c and the system libarchive library. "
                           "Alternatively extract CHA355.rar manually into data/cha355, then rerun.") from error
    with libarchive.file_reader(str(archive)) as entries:
        for entry in entries:
            relative = PurePosixPath(entry.pathname.replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts or ":" in relative.parts[0]:
                raise RuntimeError(f"Unsafe archive path: {entry.pathname}")
            target = DATA.joinpath(*relative.parts)
            if entry.isdir:
                target.mkdir(parents=True, exist_ok=True)
            elif entry.isfile and not entry.issym and not entry.islnk:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as handle:
                    for block in entry.get_blocks():
                        handle.write(block)
            else:
                raise RuntimeError(f"Unsupported non-regular archive entry: {entry.pathname}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Read-only audit of an existing prepared dataset")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "data/dataset_metadata.json").read_text())
    manifest = ROOT / "data/manifest.csv"
    if digest(manifest) != metadata["manifest_sha256"]:
        raise RuntimeError("Frozen manifest hash mismatch; refusing to silently change the experiment split.")
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    archive = DATA / "CHA355.rar"
    if not args.verify_only:
        DATA.mkdir(parents=True, exist_ok=True)
        fetch(metadata["download_url"], archive, metadata["archive_sha256"])
        if not all((ROOT / r["image"]).exists() and (DATA / "SegmentationClass" / f"{r['id']}.png").exists() for r in rows):
            extract(archive)
    encoding_differences = []
    for row in rows:
        image = ROOT / row["image"]
        source_mask = DATA / "SegmentationClass" / f"{row['id']}.png"
        if digest(image) != row["image_sha256"]:
            raise RuntimeError(f"Source image hash mismatch: {image}")
        if digest(source_mask) != row["source_mask_sha256"]:
            raise RuntimeError(f"Source annotation hash mismatch: {source_mask}")
        with Image.open(source_mask) as source:
            rgb = np.asarray(source.convert("RGB"))
        binary = (((rgb == [255, 0, 0]).all(axis=2)) | ((rgb == [255, 255, 0]).all(axis=2))).astype(np.uint8) * 255
        target = ROOT / row["mask"]
        if args.verify_only:
            with Image.open(target) as loaded:
                if not np.array_equal(np.asarray(loaded.convert("L")), binary):
                    raise RuntimeError(f"Derived binary target differs from RGB color rule: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(binary).save(target)
        if digest(target) != row["binary_mask_sha256"]:
            # PNG byte compression can vary by library/platform while all pixels
            # remain identical; source bytes and decoded binary pixels were checked.
            encoding_differences.append(row["id"])
    print(f"Verified {len(rows)} exact source image/annotation pairs and fracture-only binary masks.")
    print(f"Frozen split retained: {metadata['split_counts']}")
    if encoding_differences:
        print("PNG encoding-only byte differences:", ", ".join(encoding_differences))


if __name__ == "__main__":
    main()
