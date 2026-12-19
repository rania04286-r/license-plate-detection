import hashlib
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

import ablation
import features
import plate_evalscnd as ev
import preprocess
import synthetic


class StubCascade:
    work_side = 640

    def __init__(self):
        self.plates = {}
        self.memo = {}

    def learn(self, folder, frame):
        for _, row in frame.iterrows():
            image = cv2.imread(str(Path(folder) / row["rel_path"]))
            working, scale = preprocess.to_working(image, self.work_side)
            box = json.loads(row["boxes"])[0]
            self.plates[self.key(working)] = [v * scale for v in box]

    def key(self, working):
        return hashlib.blake2b(working.tobytes(), digest_size=16).digest()

    def on_working(self, working):
        box = self.plates[self.key(working)]
        rng = np.random.default_rng(int(working.sum()) % 100000)
        near = [synthetic.jitter(box, rng) for _ in range(3)]
        far = synthetic.background_boxes(box, rng, working.shape)
        return [b + [1.0, 0] for b in near + far]

    def working_candidates(self, image_bgr, working):
        k = self.key(working)
        if k not in self.memo:
            self.memo[k] = self.on_working(working)
        return self.memo[k]


def write_images(folder, count, seed, split, half):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        gray, box = synthetic.scene(rng)
        name = f"{split}_{half}_{seed}_{i}.jpg"
        cv2.imwrite(str(folder / name), cv2.merge([gray, gray, gray]))
        rows.append(
            {
                "image": name,
                "rel_path": name,
                "boxes": json.dumps([[int(v) for v in box]]),
                "n_boxes": 1,
                "group": f"{split}{half}{seed}{i}",
                "split": split,
                "val_half": half,
            }
        )
    return pd.DataFrame(rows)


class VariantTests(unittest.TestCase):
    def test_names_and_lengths(self):
        lengths = {name: features.feature_length(setting["spec"]) for name, setting in ablation.VARIANTS.items()}
        self.assertEqual(lengths["full"], 841)
        self.assertEqual(lengths["no HOG"], 841 - 756)
        self.assertEqual(lengths["no LBP"], 841 - 80)
        self.assertEqual(lengths["no shape"], 841 - 5)
        self.assertEqual(lengths["no refinement"], 841)

    def test_each_variant_changes_one_thing(self):
        full = ablation.VARIANTS["full"]
        for name, setting in ablation.VARIANTS.items():
            if name == "full":
                continue
            changed = 0
            for flag in ("use_hog", "use_lbp", "use_shape"):
                changed += getattr(setting["spec"], flag) != getattr(full["spec"], flag)
            changed += setting["refine"] != full["refine"]
            self.assertEqual(changed, 1, name)

    def test_unknown_variant_fails(self):
        with self.assertRaises(ValueError):
            ablation.make_model("no colour")

    def test_table_has_one_row_per_variant(self):
        table = ablation.describe_variants()
        self.assertEqual(list(table["variant"]), list(ablation.VARIANTS))


class SummaryTests(unittest.TestCase):
    def test_mean_std_and_change(self):
        rows = []
        for variant, values in (("full", (0.70, 0.72, 0.74)), ("no HOG", (0.60, 0.62, 0.64))):
            for seed, f1 in zip(ablation.SEEDS, values):
                rows.append(
                    {"variant": variant, "seed": seed, "f1": f1, "precision": 0.7, "recall": 0.7, "ap": 0.6, "pipeline_ms": 30.0}
                )
        out = ablation.summarise(pd.DataFrame(rows)).set_index("variant")
        self.assertAlmostEqual(out.loc["full", "f1_mean"], 0.72)
        self.assertAlmostEqual(out.loc["no HOG", "f1_mean"], 0.62)
        self.assertAlmostEqual(out.loc["full", "f1_std"], 0.02)
        self.assertAlmostEqual(out.loc["no HOG", "f1_change_vs_full"], -0.10)
        self.assertEqual(out.loc["full", "runs"], 3)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name)
        train = write_images(path, 40, 1, "train", "")
        tune = write_images(path, 10, 2, "val", "tune")
        hold = write_images(path, 12, 3, "val", "hold")
        cls.manifest = pd.concat([train, tune, hold], ignore_index=True)
        cls.tune, cls.hold = tune, hold
        cls.cascade = StubCascade()
        for frame in (train, tune, hold):
            cls.cascade.learn(path, frame)
        cls.prepared = ablation.prepare_training(cls.cascade, train, path)
        cls.results = {}
        cls.thresholds = {}
        for name in ("full", "no HOG", "no refinement"):
            res, threshold = ablation.run_variant(name, cls.prepared, cls.cascade, cls.manifest, path, tune, hold)
            cls.results[(name, 42)] = res
            cls.thresholds[name] = threshold
        cls.path = path

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_training_set_shapes(self):
        spec = ablation.VARIANTS["no HOG"]["spec"]
        matrix, labels, offsets, usable = ablation.training_set(self.prepared, spec)
        self.assertEqual(matrix.shape[1], 85)
        self.assertEqual(len(labels), matrix.shape[0])
        self.assertEqual(offsets.shape, (matrix.shape[0], 4))
        self.assertGreater(labels.sum(), 0)
        self.assertLess(labels.sum(), len(labels))

    def test_full_variant_finds_the_plates(self):
        self.assertGreater(self.results[("full", 42)]["f1"], 0.5)

    def test_every_variant_uses_the_same_hold_images(self):
        names = [[r["image"] for r in res["per_image"]] for res in self.results.values()]
        self.assertTrue(all(n == list(self.hold["image"]) for n in names))

    def test_thresholds_come_from_tune_only(self):
        for threshold in self.thresholds.values():
            self.assertIsNotNone(threshold)
            self.assertGreater(threshold, 0)
            self.assertLess(threshold, 1)

    def test_no_refinement_keeps_cascade_edges(self):
        model = ablation.make_model("no refinement")
        model.fit(*ablation.training_set(self.prepared, model.spec))
        self.assertIsNone(model.regressor)
        full = ablation.make_model("full")
        full.fit(*ablation.training_set(self.prepared, full.spec))
        self.assertIsNotNone(full.regressor)

    def test_paired_and_gain_tables(self):
        groups = ev.group_map(self.manifest)
        paired = ablation.paired_table(self.results, groups)
        self.assertEqual(set(paired["variant"]), {"no HOG", "no refinement"})
        self.assertTrue((paired["ci_low"] <= paired["ci_high"]).all())
        gain = ablation.gain_table(self.results, self.results[("no HOG", 42)], groups)
        self.assertEqual(len(gain), 1)
        self.assertEqual(gain.loc[0, "seed"], 42)

    def test_record_adds_times(self):
        res = self.results[("full", 42)]
        row = ablation.record("full", 42, res, 0.5, 20.0)
        self.assertEqual(row["variant"], "full")
        self.assertAlmostEqual(row["pipeline_ms"], round(20.0 + res["sec_per_image"] * 1000, 1), places=1)


if __name__ == "__main__":
    unittest.main()
