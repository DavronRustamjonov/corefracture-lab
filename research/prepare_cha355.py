"""Audit the author-released CHA355 data and make a leakage-aware binary task.

The archive has numerical image names, not borehole identifiers. The derived
groups below merge detectable repeated/overlapping views only. They do NOT
prove independence between wells or between geological specimens.
"""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cha355"
RESEARCH = ROOT / "research"
SEED = 20261214


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_one(path):
    ident = path.stem
    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
        small = np.asarray(pil.convert("L").resize((32, 32)))
    mask_path = DATA / "SegmentationClass" / (ident + ".png")
    with Image.open(mask_path) as pil:
        mask_rgb = np.asarray(pil.convert("RGB"))
        indices = np.asarray(pil)
        palette = pil.getpalette()
        mapping = {int(v): palette[int(v)*3:int(v)*3+3]
                   for v in np.unique(indices)}
    assert rgb.shape == mask_rgb.shape, ident
    # Author paper, section 5.2 / Figure 7: red=open; yellow=filled fracture.
    binary = ((mask_rgb == [255, 0, 0]).all(2) |
              (mask_rgb == [255, 255, 0]).all(2)).astype(np.uint8) * 255
    out = DATA / "binary_masks" / (ident + ".png")
    Image.fromarray(binary).save(out)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grey = cv2.resize(grey, (512, 512), interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=400, contrastThreshold=0.025)
    kp, desc = sift.detectAndCompute(grey, None)
    if desc is None:
        desc = np.empty((0, 128), np.float32)
    points = np.array([p.pt for p in kp], dtype=np.float32)
    freq = dctn(small.astype(float), norm="ortho")[:8, :8]
    phash = freq > np.median(freq[1:].ravel())
    return {
        "id": ident, "image": str(path.relative_to(ROOT)),
        "mask": str(out.relative_to(ROOT)),
        "source_mask": str(mask_path.relative_to(ROOT)),
        "width": rgb.shape[1], "height": rgb.shape[0],
        "positive_pixels": int(np.count_nonzero(binary)),
        "total_pixels": int(binary.size), "palette": mapping,
        "image_sha256": sha(path), "source_mask_sha256": sha(mask_path),
        "binary_mask_sha256": sha(out),
        "decoded_image_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "kp": points, "desc": desc, "phash": phash,
    }


def main():
    cv2.setNumThreads(1)
    (DATA / "binary_masks").mkdir(exist_ok=True)
    paths = sorted((DATA / "JPEGImages").glob("*.jpg"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(load_one, paths))
    print("Loaded and decoded", len(rows), "image-mask pairs", flush=True)
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    edges, candidates = [], set()
    for i in range(len(rows)):
        for j in range(i):
            a, b = rows[i], rows[j]
            hd = int(np.count_nonzero(a["phash"] != b["phash"]))
            if a["decoded_image_sha256"] == b["decoded_image_sha256"]:
                union(i, j)
                edges.append({"a": a["id"], "b": b["id"],
                              "method": "exact_decoded_pixels"})
            if hd <= 16:
                candidates.add((j, i))

    # Global feature search finds candidate overlapping images, then geometric
    # verification rejects visually similar but unrelated textures.
    valid = [i for i, r in enumerate(rows) if len(r["desc"]) >= 12]
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    matcher.add([rows[i]["desc"] for i in valid])
    matcher.train()
    for i in valid:
        neighbours = matcher.knnMatch(rows[i]["desc"], k=5)
        votes = Counter()
        for nn in neighbours:
            seen = set()
            for m in nn:
                j = valid[m.imgIdx]
                if j != i and j not in seen and m.distance < 260:
                    votes[j] += 1
                    seen.add(j)
        for j, count in votes.most_common(18):
            if count >= 4:
                candidates.add(tuple(sorted((i, j))))
    print("Geometric candidate pairs:", len(candidates), flush=True)

    def verify(pair):
        i, j = pair
        a, b = rows[i], rows[j]
        if len(a["desc"]) < 12 or len(b["desc"]) < 12:
            return None
        nn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a["desc"], b["desc"], k=2)
        good = [m for m, n in nn if m.distance < 0.75*n.distance]
        if len(good) < 10:
            return None
        pa = np.array([a["kp"][m.queryIdx] for m in good], np.float32)
        pb = np.array([b["kp"][m.trainIdx] for m in good], np.float32)
        transform, inlier = cv2.estimateAffinePartial2D(
            pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4,
            maxIters=2000, confidence=0.995)
        if transform is None or inlier is None:
            return None
        n_in = int(inlier.sum())
        frac = n_in / len(good)
        if n_in < 10 or frac < 0.45:
            return None
        area_a = cv2.contourArea(cv2.convexHull(pa[inlier[:, 0] > 0]))
        area_b = cv2.contourArea(cv2.convexHull(pb[inlier[:, 0] > 0]))
        scale = float(np.sqrt(np.linalg.det(transform[:, :2])))
        if min(area_a, area_b) < 600 or not (0.2 < scale < 5):
            return None
        return {"a": a["id"], "b": b["id"], "method": "SIFT_affine_overlap",
                "matches": len(good), "inliers": n_in,
                "inlier_fraction": frac, "scale": scale,
                "hamming_phash": int(np.count_nonzero(a["phash"] != b["phash"]))}

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(verify, sorted(candidates)))
    id_index = {r["id"]: i for i, r in enumerate(rows)}
    for e in verified:
        if e:
            edges.append(e)
            union(id_index[e["a"]], id_index[e["b"]])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[find(i)].append(r["id"])
    for i, r in enumerate(rows):
        r["group"] = "viewgroup_" + rows[find(i)]["id"]
    group_lists = sorted(groups.values(), key=lambda x: (-len(x), x))
    print("Overlap edges:", len(edges), "groups:", len(groups),
          "largest:", group_lists[:12], flush=True)
    clean = [{k: v for k, v in r.items() if k not in {"kp", "desc", "phash"}}
             for r in rows]
    evidence = {
        "dataset": "CHA355", "archive_sha256": sha(DATA / "CHA355.rar"),
        "n_images": len(rows), "group_count": len(groups),
        "grouping_method": "exact decoded pixels + pHash candidates + global SIFT nearest-neighbour candidates + affine RANSAC geometric verification",
        "grouping_limit": "These are detectable overlapping-view groups. Borehole/core identities are absent from the public archive; non-overlapping correlated views may remain in different groups. No borehole-independent generalization claim is supported.",
        "edges": edges, "groups": group_lists, "files": clean,
        "label_rule": {"positive_rgb": [[255, 0, 0], [255, 255, 0]],
                       "meaning": ["open fracture", "filled fracture"],
                       "reference": "Lai et al. 2024, DOI 10.3389/feart.2023.1331391, section 5.2 and Figure 7",
                       "palette_index_warning": "Numeric label-to-color mappings differ between files; decode palettes before binarization."},
        "official_split": "Article describes 266/71/18, but public RAR contains no split lists or borehole/source names. That exact official split cannot be reproduced.",
    }
    (RESEARCH / "cha355_audit.json").write_text(json.dumps(evidence, indent=2))
    with (DATA / "audited_sources.csv").open("w", newline="") as out:
        columns = ["id", "image", "mask", "group", "width", "height", "positive_pixels", "total_pixels", "image_sha256", "source_mask_sha256", "binary_mask_sha256"]
        w = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(clean)


if __name__ == "__main__":
    main()
