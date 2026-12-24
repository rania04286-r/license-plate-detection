import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import plate_pipeline as pp
import plate_type as pt


class FixedDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, image):
        return [list(b) for b in self.boxes]


class FixedModel:
    def __init__(self, label="military"):
        self.label = label
        self.seen = []

    def predict(self, x):
        self.seen.append(x.shape)
        return np.array([self.label] * len(x))


def red_scene():
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    image[80:120, 100:300] = (40, 30, 200)
    return image


class TopBox(unittest.TestCase):
    def test_keeps_the_highest_score_after_nms(self):
        found = [[100, 80, 300, 120, 1.0], [102, 82, 298, 118, 3.0], [10, 10, 60, 30, 2.0]]
        self.assertEqual(pp.top_box(found, 400, 200)[:4], [102.0, 82.0, 298.0, 118.0])

    def test_returns_none_without_detections(self):
        self.assertIsNone(pp.top_box([], 400, 200))

    def test_overlap_with_the_reference(self):
        self.assertEqual(pp.best_overlap([100, 80, 300, 120], [[100, 80, 300, 120]]), 1.0)
        self.assertEqual(pp.best_overlap(None, [[100, 80, 300, 120]]), 0.0)


class OneImage(unittest.TestCase):
    def test_box_is_cropped_and_classified(self):
        model = FixedModel()
        result = pp.run_one(red_scene(), [[100, 80, 300, 120]], FixedDetector([[100, 80, 300, 120, 2.0]]), model)
        self.assertEqual(result["predicted"], "military")
        self.assertEqual(result["iou"], 1.0)
        self.assertEqual(model.seen[0][0], 1)

    def test_no_detection_gives_no_plate(self):
        result = pp.run_one(red_scene(), [[100, 80, 300, 120]], FixedDetector([]), FixedModel())
        self.assertEqual(result["predicted"], pp.NO_PLATE)
        self.assertIsNone(result["box"])


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        rows = []
        for i, split in enumerate(["val", "val", "test"]):
            name = f"quandoi{i}_jpg.rf." + "a" * 32 + ".jpg"
            cv2.imwrite(str(Path(self.folder.name) / name), red_scene())
            rows.append({"image": name, "rel_path": name, "width": 400, "height": 200, "n_boxes": 1, "boxes": json.dumps([[100, 80, 300, 120]]), "group": i, "split": split, "val_half": "hold" if split == "val" else None})
        self.manifest = pd.DataFrame(rows)

    def tearDown(self):
        self.folder.cleanup()

    def test_runs_on_hold_and_summarises(self):
        rows = pt.take(pt.plate_table(self.manifest), "hold")
        detector = FixedDetector([[110, 85, 290, 118, 2.0]])
        table = pp.run_pipeline(rows, self.manifest, self.folder.name, detector, FixedModel())
        self.assertEqual(len(table), 2)
        self.assertTrue(table["located"].all())
        summary = pp.summarise("pipeline", table)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["share_located"], 1.0)
        matrix = pp.confusion_with_missing(table)
        self.assertIn(pp.NO_PLATE, matrix.columns)
        self.assertEqual(int(matrix.loc["military", "military"]), 2)

    def test_one_search_several_classifiers(self):
        rows = pt.take(pt.plate_table(self.manifest), "hold")
        detector = FixedDetector([[110, 85, 290, 118, 2.0]])
        tables = pp.run_pipeline_models(rows, self.manifest, self.folder.name, detector, {"a": FixedModel("military"), "b": FixedModel("car")})
        self.assertEqual(set(tables), {"a", "b"})
        self.assertTrue((tables["a"]["predicted"] == "military").all())
        self.assertTrue((tables["b"]["predicted"] == "car").all())
        self.assertEqual(tables["a"]["iou"].tolist(), tables["b"]["iou"].tolist())

    def test_test_split_is_refused(self):
        rows = pt.plate_table(self.manifest, allow_test=True)
        with self.assertRaises(PermissionError):
            pp.run_pipeline(rows, self.manifest, self.folder.name, FixedDetector([]), FixedModel())

    def test_test_split_runs_only_when_allowed(self):
        rows = pt.take(pt.plate_table(self.manifest, allow_test=True), "test", allow_test=True)
        detector = FixedDetector([[110, 85, 290, 118, 2.0]])
        table = pp.run_pipeline(rows, self.manifest, self.folder.name, detector, FixedModel(), allow_test=True)
        self.assertEqual(len(table), 1)
        self.assertTrue(table["located"].all())
        with self.assertRaises(PermissionError):
            pp.run_pipeline(rows, self.manifest, self.folder.name, detector, FixedModel(), allow_test=False)


if __name__ == "__main__":
    unittest.main()



def test_transform_applied_before_finder(monkeypatch):
    import numpy as np
    import pandas as pd
    import plate_pipeline as pp
    import plate_type as pt

    original = np.full((40, 80, 3), 200, dtype=np.uint8)
    seen = []

    def fake_read_image(by_image, image_id, data_dir):
        return original.copy()

    def fake_finder(image):
        seen.append(image.copy())
        return []

    def darken(image):
        return (image * 0.5).astype(np.uint8)

    monkeypatch.setattr(pt, "read_image", fake_read_image)

    manifest = pd.DataFrame([{
        "image": "example.jpg",
        "boxes": "[]"
    }])

    rows = pd.DataFrame([{
        "image": "example.jpg",
        "group": 1,
        "split": "val",
        "label": "car"
    }])

    result = pp.run_pipeline_models(
        rows,
        manifest,
        data_dir="unused",
        detector=fake_finder,
        models={"dummy": object()},
        transform=darken
    )

    assert len(seen) == 1
    assert np.all(seen[0] == 100)
    assert result["dummy"].iloc[0]["predicted"] == pp.NO_PLATE
    assert np.all(original == 200)
