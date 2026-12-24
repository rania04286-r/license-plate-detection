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

import plate_type as pt
import robustness


def plate_picture(background, text=(0, 0, 0), size=(96, 48)):
    crop = np.full((size[1], size[0], 3), background, dtype=np.uint8)
    for x in range(10, size[0] - 10, 12):
        cv2.rectangle(crop, (x, 12), (x + 5, size[1] - 12), text, -1)
    return crop


def manifest_rows():
    rows = []
    names = ["CarLongPlate12_jpg.rf." + "a" * 32 + ".jpg", "xemay7_jpg.rf." + "b" * 32 + ".jpg", "boderquandoi3_jpg.rf." + "c" * 32 + ".jpg", "pic_001_jpg.rf." + "d" * 32 + ".jpg"]
    splits = [("train", None), ("val", "tune"), ("val", "hold"), ("test", None)]
    for i, (name, (split, half)) in enumerate(zip(names, splits)):
        boxes = [[10, 10, 40, 20], [50, 30, 150, 60]]
        rows.append({"image": name, "rel_path": name, "width": 200, "height": 100, "n_boxes": 2, "boxes": json.dumps(boxes), "group": i, "split": split, "val_half": half})
    return pd.DataFrame(rows)


class Labels(unittest.TestCase):
    def test_file_names_give_the_class(self):
        tail = "_jpg.rf." + "0" * 32 + ".jpg"
        expected = {
            "CarLongPlate5": "car",
            "CarLongPlateGen3904": "car",
            "xemay2489": "motorbike",
            "xemayBigPlate12": "motorbike",
            "quandoi7": "military",
            "rotatequandoi7": "military",
            "brightnessngoaigiao3": "diplomatic",
            "ngoaigiao0": "diplomatic",
            "Cars12_png": "foreign",
            "pic_301": "foreign",
            "quandoiX": "foreign",
        }
        for stem, label in expected.items():
            self.assertEqual(pt.category_of(stem + tail), label, stem)

    def test_table_uses_the_largest_box_and_locks_test(self):
        table = pt.plate_table(manifest_rows())
        self.assertNotIn("test", set(table["split"]))
        self.assertEqual(list(table["part"]), ["train", "tune", "hold"])
        self.assertEqual(list(table["label"]), ["car", "motorbike", "military"])
        self.assertEqual(table.loc[0, ["x1", "y1", "x2", "y2"]].tolist(), [50, 30, 150, 60])
        self.assertEqual(len(pt.plate_table(manifest_rows(), allow_test=True)), 4)

    def test_take_refuses_the_test_part(self):
        table = pt.plate_table(manifest_rows(), allow_test=True)
        with self.assertRaises(PermissionError):
            pt.take(table, "test")
        self.assertEqual(len(pt.take(table, "hold")), 1)

    def test_take_opens_the_test_part_only_when_asked(self):
        table = pt.plate_table(manifest_rows(), allow_test=True)
        self.assertEqual(len(pt.take(table, "test", allow_test=True)), 1)
        with self.assertRaises(PermissionError):
            pt.take(table, "test", allow_test=False)


class Features(unittest.TestCase):
    def test_crop_has_the_requested_size(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(pt.crop_plate(image, [50, 30, 150, 60]).shape, (48, 96, 3))
        self.assertEqual(pt.crop_plate(image, [50, 30, 150, 60], size=(64, 32)).shape, (32, 64, 3))

    def test_red_and_white_plates_are_told_apart_by_colour(self):
        red = pt.colour_vector(plate_picture((40, 30, 200), (255, 255, 255)))
        white = pt.colour_vector(plate_picture((235, 235, 235)))
        names = list(pt.COLOUR_NAMES)
        red_share = np.mean([red[i * len(names) + names.index("red")] for i in range(pt.STRIPS)])
        white_share = np.mean([white[i * len(names) + names.index("white")] for i in range(pt.STRIPS)])
        self.assertGreater(red_share, 0.5)
        self.assertGreater(white_share, 0.5)
        self.assertLess(np.mean([white[i * len(names) + names.index("red")] for i in range(pt.STRIPS)]), 0.05)

    def test_feature_groups_change_the_length(self):
        crop = plate_picture((235, 235, 235))
        row = {"x1": 0, "y1": 0, "x2": 96, "y2": 48, "width": 200, "height": 100}
        lengths = {g: len(pt.describe(crop, row, (g,))) for g in pt.FEATURE_GROUPS}
        self.assertEqual(len(pt.describe(crop, row)), sum(lengths.values()))
        self.assertEqual(lengths["shape"], 2)
        with self.assertRaises(ValueError):
            pt.describe(crop, row, ("edges",))
        with self.assertRaises(ValueError):
            pt.describe(crop, row, ())

    def test_contrast_choice_changes_texture_only(self):
        crop = plate_picture((120, 120, 120), (90, 90, 90))
        row = {"x1": 0, "y1": 0, "x2": 96, "y2": 48, "width": 200, "height": 100}
        plain = pt.describe(crop, row, ("hog",), "none")
        equal = pt.describe(crop, row, ("hog",), "equalise")
        self.assertEqual(plain.shape, equal.shape)
        self.assertTrue(np.array_equal(pt.describe(crop, row, ("colour",), "none"), pt.describe(crop, row, ("colour",), "clahe")))
        with self.assertRaises(ValueError):
            pt.describe(crop, row, ("hog",), "sharpen")


class Scores(unittest.TestCase):
    def test_macro_f1_skips_classes_that_are_absent(self):
        self.assertEqual(pt.macro_f1(["car", "car", "military"], ["car", "car", "military"]), 1.0)
        self.assertAlmostEqual(pt.macro_f1(["car", "military"], ["car", "car"]), (2 / 3 + 0) / 2, places=6)

    def test_bootstrap_interval_holds_the_estimate(self):
        rng = np.random.default_rng(0)
        truth = rng.choice(["car", "motorbike", "foreign"], size=120)
        guess = np.where(rng.random(120) < 0.8, truth, "car")
        low, high = pt.bootstrap_macro_f1(truth, guess, np.arange(120) // 2, n=200)
        self.assertLessEqual(low, pt.macro_f1(truth, guess))
        self.assertGreaterEqual(high, pt.macro_f1(truth, guess))

    def test_paired_change_is_zero_for_the_same_predictions(self):
        truth = ["car", "motorbike", "foreign", "car"] * 10
        change = pt.paired_change(truth, truth, truth, np.arange(40), n=100)
        self.assertEqual(change["change"], 0.0)
        self.assertFalse(change["excludes_zero"])

    def test_four_class_view_leaves_out_diplomatic_plates(self):
        truth = ["car", "diplomatic", "foreign", "car"] * 5
        guess = ["car", "foreign", "foreign", "car"] * 5
        kept_true, kept_pred, kept_groups = pt.leave_out(truth, guess, np.arange(20))
        self.assertNotIn("diplomatic", set(kept_true))
        self.assertEqual(len(kept_true), 15)
        self.assertEqual(pt.macro_f1(kept_true, kept_pred), 1.0)
        row = pt.summary_row("x", truth, guess, np.arange(20), 0.001)
        self.assertEqual(row["macro_f1_4"], 1.0)
        self.assertLess(row["macro_f1"], 1.0)
        self.assertEqual(pt.paired_change(truth, guess, guess, np.arange(20), n=50, without="diplomatic")["change"], 0.0)

    def test_failures_keep_only_wrong_plates(self):
        rows = pd.DataFrame({"image": ["a", "b", "c"]})
        wrong = pt.failures(rows, ["car", "military", "foreign"], ["car", "car", "foreign"])
        self.assertEqual(list(wrong["image"]), ["b"])
        self.assertEqual(list(wrong["predicted"]), ["car"])


class Classifiers(unittest.TestCase):
    def test_each_kind_learns_two_obvious_classes(self):
        reds = [plate_picture((40, 30, 200), (255, 255, 255)) for _ in range(20)]
        whites = [plate_picture((235, 235, 235)) for _ in range(20)]
        x = np.vstack([pt.colour_vector(c) for c in reds + whites])
        y = np.array(["military"] * 20 + ["car"] * 20)
        for kind in ("svm_linear", "svm_rbf", "forest"):
            model = pt.make_classifier(kind).fit(x, y)
            self.assertEqual(list(model.predict(x[[0, -1]])), ["military", "car"], kind)
        with self.assertRaises(ValueError):
            pt.make_classifier("knn")


class Loading(unittest.TestCase):
    def test_crops_for_several_margins_and_a_transform(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = manifest_rows()
            image = np.zeros((100, 200, 3), dtype=np.uint8)
            image[30:60, 50:150] = (40, 30, 200)
            for name in manifest["rel_path"]:
                cv2.imwrite(str(Path(folder) / name), image)
            rows = pt.plate_table(manifest)
            crops = pt.load_crops_multi(rows, manifest, folder, (0.0, 0.3))
            self.assertEqual(set(crops), {0.0, 0.3})
            self.assertEqual(crops[0.0].shape, (3, 48, 96, 3))
            self.assertGreater(crops[0.0][:, :, :, 2].mean(), crops[0.3][:, :, :, 2].mean())
            darker = pt.load_crops(rows, manifest, folder, context=0.0, transform=lambda im: robustness.dim(im, 0.5))
            self.assertLess(darker.mean(), crops[0.0].mean())
            path = Path(folder) / "crops.npz"
            pt.save_crops(path, crops[0.0], rows)
            self.assertTrue(np.array_equal(pt.read_crops(path, rows), crops[0.0]))
            with self.assertRaises(ValueError):
                pt.read_crops(path, rows.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
