import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import groups
import verify_claims


def make_frame(count=300, seed=5):
    rng = np.random.default_rng(seed)
    names = [f"img{k:04d}_jpg.rf.{k:032x}.jpg" for k in range(count)]
    names[100] = f"quandoi7_jpg.rf.{100:032x}.jpg"
    names[101] = f"boderquandoi7_jpg.rf.{101:032x}.jpg"
    plain = rng.integers(0, 2, (count, 64)).astype(np.float32)
    mirrored = rng.integers(0, 2, (count, 64)).astype(np.float32)
    for k in range(0, 60, 2):
        plain[k + 1] = plain[k]
        mirrored[k + 1] = mirrored[k]
    pairs = groups.find_pairs(plain, mirrored)
    limit, labels, history = groups.choose_limit(count, pairs)
    n_groups, merged, keys = groups.merge_by_name(pd.Series(names), labels)
    frame = pd.DataFrame({"image": names, "rel_path": ["train/" + n for n in names], "xml": "x.xml"})
    frame["width"] = 640
    frame["height"] = 480
    boxes = []
    for k in range(count):
        w = float(rng.uniform(40, 300))
        h = w / float(rng.uniform(1.2, 4.0))
        boxes.append([[100, 100, int(100 + w), int(100 + h)]])
    frame["boxes"] = [json.dumps(b) for b in boxes]
    frame["n_boxes"] = 1
    frame["group"] = merged
    frame["split"] = groups.split_by_group(merged)
    frame["val_half"] = groups.validation_halves(frame)
    frame["roboflow_split"] = rng.choice(["train", "valid", "test"], count)
    return frame, plain, mirrored


def reload(frame):
    saved = frame.drop(columns=[c for c in ("box_list",) if c in frame])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "manifest.csv"
        saved.to_csv(path, index=False)
        return verify_claims.load_manifest(path)


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.plain, self.mirrored = make_frame()
        self.manifest = reload(self.frame)

    def test_consistent_manifest_passes_every_check(self):
        checks = verify_claims.leakage_checks(self.manifest, None)
        self.assertTrue((checks.result == "pass").all(), checks)

    def test_split_group_is_caught(self):
        broken = self.manifest.copy()
        group = broken.group[broken.split == "train"].iloc[0]
        other = broken.index[broken.split == "test"][0]
        broken.loc[other, "group"] = group
        checks = verify_claims.leakage_checks(broken, None)
        row = checks[checks.check == "groups that appear in more than one split"].iloc[0]
        self.assertEqual(row.result, "FAIL")

    def test_box_outside_image_is_caught(self):
        broken = self.manifest.copy()
        broken.at[3, "box_list"] = [[600, 100, 700, 150]]
        checks = verify_claims.leakage_checks(broken, None)
        row = checks[checks.check == "boxes outside their image or empty"].iloc[0]
        self.assertEqual(row.found, 1)

    def test_claims_flag_a_different_image_count(self):
        claims = verify_claims.stage2_claims(self.manifest, None)
        row = claims[claims.claim == "images"].iloc[0]
        self.assertEqual(row.verdict, "differs")
        self.assertEqual(row.found, 300)

    def test_name_linked_copies_are_counted(self):
        claims = verify_claims.stage2_claims(self.manifest, None)
        edited = claims[claims.claim == "edited copies found by file name"].iloc[0]
        sources = claims[claims.claim == "source photographs behind the named pictures"].iloc[0]
        self.assertEqual(edited.found, 1)
        self.assertEqual(sources.found, 1)

    def test_shapes_and_ceiling(self):
        plates = verify_claims.plate_table(self.manifest)
        percentiles, views, ceiling = verify_claims.shape_tables(plates)
        self.assertEqual(int(views.plates.sum()), len(plates))
        self.assertTrue(0 <= float(ceiling.recall_ceiling_percent.iloc[0]) <= 100)


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.plain, self.mirrored = make_frame()
        self.manifest = reload(self.frame)

    def test_nearest_distance_sees_twin_and_flipped_twin(self):
        plain = self.plain.copy()
        mirrored = self.mirrored.copy()
        plain[250] = plain[10]
        plain[251] = plain[11]
        plain[251][:2] = 1 - plain[251][:2]
        plain[252] = mirrored[12]
        rows = np.array([250, 251, 252])
        others = np.arange(0, 60)
        best, partner = verify_claims.nearest_distances(plain, mirrored, rows, others)
        self.assertEqual(best[0], 0)
        self.assertEqual(best[1], 2)
        self.assertEqual(best[2], 0)

    def test_regroup_reproduces_the_manifest(self):
        result = verify_claims.regroup_check(self.manifest, self.plain, self.mirrored)
        self.assertTrue(result["same_grouping"])
        self.assertTrue(result["same_split"])
        self.assertTrue(result["same_validation_halves"])

    def test_regroup_notices_a_changed_manifest(self):
        broken = self.manifest.copy()
        broken["group"] = np.arange(len(broken))
        result = verify_claims.regroup_check(broken, self.plain, self.mirrored)
        self.assertFalse(result["same_grouping"])


class RunTests(unittest.TestCase):
    def test_whole_run_writes_every_file(self):
        frame, plain, mirrored = make_frame()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            frame.to_csv(folder / "manifest.csv", index=False)
            np.savez_compressed(folder / "fingerprints.npz", images=np.array(frame.image.tolist(), dtype=object), plain=plain, mirrored=mirrored)
            text, summary = verify_claims.run(folder / "manifest.csv", folder / "missing.csv", folder / "fingerprints.npz", folder / "out")
            for name in ("claims.csv", "leakage_checks.csv", "splits.csv", "plate_shapes.csv", "recall_ceiling.csv", "nearest_other_split.csv", "verify_report.txt", "verify_summary.json"):
                self.assertTrue((folder / "out" / name).exists(), name)
            self.assertEqual(summary["checks_failed"], [])
            self.assertTrue(summary["regroup"]["same_grouping"])
            self.assertIn("Rebuilding the groups", text)
            self.assertEqual(summary["our_test_images_within_3_bits_of_train_or_val"], 0)


if __name__ == "__main__":
    unittest.main()
