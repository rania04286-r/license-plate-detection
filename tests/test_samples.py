import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_samples as cs
import make_sample_set as ms
import plate_evalscnd as ev
import plate_type as pt
import predict_plate


class FixedFinder:
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, image):
        return [list(b) for b in self.boxes]


class FixedModel:
    def predict(self, x):
        return np.array(["military"] * len(x))


def red_scene():
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    image[80:120, 100:300] = (40, 30, 200)
    return image


def expected_from(photos, finder):
    rows = []
    for path in predict_plate.photos_in(photos):
        got = predict_plate.predict(predict_plate.read_photo(path), finder, FixedModel())
        rows.append({"photo": path.name, "true_type": "military", "type": got["type"], "box": got["box"], "plate_score": got["plate_score"]})
    return pd.DataFrame(rows)


class Check(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.photos = Path(self.folder.name) / "photos"
        self.photos.mkdir()
        for name in ("a.jpg", "b.jpg"):
            cv2.imwrite(str(self.photos / name), red_scene())
        self.finder = FixedFinder([[110, 85, 290, 118, 2.0]])
        self.expected = expected_from(self.photos, self.finder)

    def tearDown(self):
        self.folder.cleanup()

    def run_check(self, expected, finder=None, **kwargs):
        return cs.check(self.photos, expected, finder or self.finder, FixedModel(), **kwargs)

    def test_same_system_passes(self):
        table = self.run_check(self.expected)
        self.assertEqual(int(table["ok"].sum()), 2)

    def test_the_expected_file_round_trips_through_csv(self):
        path = Path(self.folder.name) / "predictions.csv"
        self.expected.to_csv(path, index=False)
        table = self.run_check(pd.read_csv(path))
        self.assertTrue(table["ok"].all())

    def test_a_small_box_shift_is_allowed_but_a_large_one_is_not(self):
        near = self.run_check(self.expected, FixedFinder([[111, 85, 291, 118, 2.0]]))
        far = self.run_check(self.expected, FixedFinder([[120, 85, 300, 118, 2.0]]))
        self.assertTrue(near["ok"].all())
        self.assertFalse(far["ok"].any())

    def test_a_different_type_fails(self):
        changed = self.expected.copy()
        changed.loc[0, "type"] = "car"
        table = self.run_check(changed)
        self.assertEqual(list(table["ok"]), [False, True])

    def test_a_missing_photo_fails(self):
        extra = pd.concat([self.expected, self.expected.iloc[[0]].assign(photo="gone.jpg")], ignore_index=True)
        table = self.run_check(extra)
        self.assertEqual(table.loc[2, "found_type"], "photo missing")
        self.assertFalse(table.loc[2, "ok"])

    def test_no_plate_expected_and_found(self):
        none = expected_from(self.photos, FixedFinder([]))
        path = Path(self.folder.name) / "none.csv"
        none.to_csv(path, index=False)
        table = self.run_check(pd.read_csv(path), FixedFinder([]))
        self.assertTrue(table["ok"].all())
        self.assertFalse(self.run_check(pd.read_csv(path)).iloc[0]["ok"])

    def test_main_stops_when_something_differs(self):
        expected = self.expected.copy()
        expected.loc[0, "type"] = "car"
        path = Path(self.folder.name) / "expected.csv"
        expected.to_csv(path, index=False)
        with patch.object(predict_plate, "load_system", lambda: (self.finder, FixedModel())):
            with self.assertRaises(SystemExit):
                cs.main(["--photos", str(self.photos), "--expected", str(path)])
            self.expected.to_csv(path, index=False)
            cs.main(["--photos", str(self.photos), "--expected", str(path)])


def manifest_rows():
    plan = []
    for number, (prefix, count) in enumerate((("CarLongPlate", 4), ("xemay", 4), ("quandoi", 3), ("ngoaigiao", 3), ("pic_", 4))):
        for i in range(count):
            plan.append((prefix + str(i), "val", "hold", 100 * number + i // 2))
    plan.append(("CarLongPlate90", "test", None, 990))
    plan.append(("CarLongPlate91", "train", None, 991))
    rows = []
    for stem, split, half, group in plan:
        name = f"{stem}_jpg.rf." + "c" * 32 + ".jpg"
        rows.append(
            {
                "image": name,
                "rel_path": name,
                "width": 400,
                "height": 200,
                "n_boxes": 1,
                "boxes": json.dumps([[100, 80, 300, 120]]),
                "group": group,
                "split": split,
                "val_half": half,
            }
        )
    return pd.DataFrame(rows)


class Make(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.manifest = manifest_rows()
        for name in self.manifest["image"]:
            cv2.imwrite(str(self.data / name), red_scene())
        patches = [
            patch.object(ms.config, "DATA", self.data),
            patch.object(ev, "load_manifest", lambda path, verbose=True: self.manifest),
            patch.object(predict_plate, "load_system", lambda *args, **kwargs: (FixedFinder([[110, 85, 290, 118, 2.0]]), FixedModel())),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.folder.cleanup()

    def test_choice_has_two_per_class_from_hold_only(self):
        chosen = ms.choose(pt.plate_table(self.manifest))
        self.assertEqual(chosen["label"].value_counts().to_dict(), {c: 2 for c in pt.CLASSES})
        self.assertEqual(set(chosen["part"]), {"hold"})
        self.assertEqual(chosen["group"].nunique(), len(chosen))

    def test_choice_is_repeatable(self):
        table = pt.plate_table(self.manifest)
        self.assertEqual(list(ms.choose(table)["image"]), list(ms.choose(table)["image"]))

    def test_main_writes_photos_and_expected_outputs_then_refuses_a_second_run(self):
        out = self.root / "samples"
        ms.main(["--out", str(out)])
        self.assertEqual(len(list((out / "photos").iterdir())), 10)
        table = pd.read_csv(out / "expected" / "predictions.csv")
        self.assertEqual(list(table.columns), ["photo", "true_type", "type", "box", "plate_score"])
        self.assertEqual(set(table["true_type"]), set(pt.CLASSES))
        self.assertEqual(len(list((out / "expected").glob("*_result.jpg"))), 10)
        result = cs.check(out / "photos", table, FixedFinder([[110, 85, 290, 118, 2.0]]), FixedModel())
        self.assertTrue(result["ok"].all())
        with self.assertRaises(SystemExit):
            ms.main(["--out", str(out)])

    def test_missing_photos_are_explained(self):
        with patch.object(ms.config, "DATA", self.root / "nowhere"):
            with self.assertRaises(SystemExit):
                ms.main(["--out", str(self.root / "samples")])


if __name__ == "__main__":
    unittest.main()
