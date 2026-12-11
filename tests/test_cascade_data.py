import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cascade_data
import preprocess
import synthetic


class ViewTests(unittest.TestCase):
    def test_view_of(self):
        self.assertEqual(cascade_data.view_of([0, 0, 330, 100]), "wide")
        self.assertEqual(cascade_data.view_of([0, 0, 130, 100]), "square")
        self.assertEqual(cascade_data.view_of([0, 0, 220, 100]), "wide")
        self.assertEqual(cascade_data.view_of([0, 0, 50, 100]), None)
        self.assertEqual(cascade_data.view_of([0, 0, 900, 100]), None)
        self.assertEqual(cascade_data.view_of([0, 0, 0, 100]), None)


class CropTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_positive_crops_have_window_size(self):
        gray, box = synthetic.scene(self.rng, 400, 640)
        found, skipped = cascade_data.positive_crops(gray, 1.0, [box])
        self.assertEqual(len(found), 1)
        name, crop = found[0]
        spec = cascade_data.VIEWS[name]
        self.assertEqual(crop.shape, (spec["h"], spec["w"]))
        self.assertEqual(sum(skipped.values()), 0)

    def test_tiny_plate_is_skipped(self):
        gray, _ = synthetic.scene(self.rng, 400, 640)
        found, skipped = cascade_data.positive_crops(gray, 1.0, [[10, 10, 30, 16]])
        self.assertEqual(found, [])
        self.assertEqual(skipped["too small"], 1)

    def test_negatives_never_contain_a_plate(self):
        for seed in range(12):
            rng = np.random.default_rng(seed)
            gray, box = synthetic.scene(rng, 400, 640)
            gray[gray >= 200] = 150
            gray[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = 255
            patches = cascade_data.negative_patches(gray, 1.0, [box], rng, count=4)
            self.assertGreater(len(patches), 0)
            for patch in patches:
                self.assertEqual(patch.shape, (cascade_data.NEG_PATCH[1], cascade_data.NEG_PATCH[0]))
                self.assertFalse((patch == 255).any())

    def test_small_image_gives_no_negatives(self):
        gray = np.zeros((60, 100), dtype=np.uint8)
        self.assertEqual(cascade_data.negative_patches(gray, 1.0, [], self.rng), [])


class BuildTests(unittest.TestCase):
    def test_build_writes_lists_and_uses_only_training_rows(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "raw"
            data.mkdir()
            rows = []
            for k in range(14):
                gray, box = synthetic.scene(rng, 300, 480)
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                name = f"img{k}.jpg"
                if k < 10:
                    cv2.imwrite(str(data / name), bgr)
                rows.append({"image": name, "rel_path": name, "boxes": json.dumps([[int(v) for v in box]]), "split": "train" if k < 10 else "val"})
            manifest = pd.DataFrame(rows)
            summary, skipped, config = cascade_data.build(manifest, data, tmp / "out", workers=2)
            out = tmp / "out"
            wide = (out / "pos_wide.txt").read_text().splitlines()
            square = (out / "pos_square.txt").read_text().splitlines()
            negatives = (out / "neg.txt").read_text().splitlines()
            self.assertEqual(len(wide) + len(square) + skipped["too small"] + skipped["no view"], 10)
            self.assertEqual(skipped["unreadable"], 0)
            self.assertGreater(len(negatives), 0)
            for line in wide[:3]:
                path, count, x, y, w, h = line.split()
                self.assertTrue((out / path).exists())
                self.assertEqual((count, x, y, w, h), ("1", "0", "0", "52", "16"))
            for line in negatives[:3]:
                self.assertTrue((out / line).exists())
            self.assertEqual(json.loads((out / "config.json").read_text()), config)
            self.assertEqual(set(summary["view"]), {"wide", "square"})


class WorkingSizeTests(unittest.TestCase):
    def test_longest_side_is_working_side(self):
        for shape in ((303, 472, 3), (4032, 3024, 3), (200, 200, 3)):
            image = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
            working, scale = preprocess.to_working(image)
            self.assertEqual(max(working.shape), preprocess.WORK_SIDE)
            self.assertAlmostEqual(scale, preprocess.WORK_SIDE / max(shape[:2]))
            self.assertEqual(working.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
