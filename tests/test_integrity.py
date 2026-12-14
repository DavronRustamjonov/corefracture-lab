"""Checks for scientifically consequential failure modes, not UI cosmetics."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corefracture.data import read_manifest
from corefracture.metrics import confusion, scores


class MetricsTests(unittest.TestCase):
    def test_foreground_metrics_do_not_hide_errors_in_background_accuracy(self):
        target = np.array([1, 1, 0, 0], bool)
        pred = np.array([1, 0, 1, 0], bool)
        count = confusion(pred, target)
        self.assertEqual(count, {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        result = scores(count)
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertAlmostEqual(result["dice"], 0.5)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)

    def test_empty_truth_with_false_positive_is_not_a_perfect_mask(self):
        result = scores(confusion([1, 0], [0, 0]))
        self.assertEqual(result["dice"], 0)
        self.assertEqual(result["iou"], 0)


class LeakageTests(unittest.TestCase):
    def write_fixture(self, root, groups, duplicate=False):
        rows = []
        for i, (split, group) in enumerate(zip(("train", "val", "test"), groups)):
            image, mask = f"image{i}.png", f"mask{i}.png"
            Image.new("RGB", (4, 4), (i * 40 if not duplicate else 20, 10, 30)).save(root / image)
            Image.new("L", (4, 4), 255).save(root / mask)
            rows.append({"id": str(i), "image": image, "mask": mask, "group": group, "split": split})
        path = root / "manifest.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0])); writer.writeheader(); writer.writerows(rows)
        return path

    def test_same_source_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_fixture(root, ["core1", "core2", "core1"])
            with self.assertRaisesRegex(ValueError, "SOURCE LEAKAGE"):
                read_manifest(path, root)

    def test_identical_content_cannot_cross_splits_even_with_new_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_fixture(root, ["core1", "core2", "core3"], duplicate=True)
            with self.assertRaisesRegex(ValueError, "DUPLICATE LEAKAGE"):
                read_manifest(path, root)


if __name__ == "__main__":
    unittest.main()
