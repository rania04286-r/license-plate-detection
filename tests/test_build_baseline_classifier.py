import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_baseline_classifier as bb
import plate_evalscnd as ev
import predict_plate


def scene(red):
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    image[80:120, 100:300] = (40, 30, 200) if red else (240, 240, 240)
    return image


class Rebuild(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.photos = self.root / "photos"
        self.photos.mkdir()
        plan = [("train", None, True)] * 4 + [("train", None, False)] * 4 + [("val", "tune", True), ("val", "tune", False), ("val", "hold", True), ("val", "hold", False)]
        rows = []
        for i, (split, half, red) in enumerate(plan):
            name = ("quandoi" if red else "CarLongPlate") + f"{i}_jpg.rf." + "b" * 32 + ".jpg"
            cv2.imwrite(str(self.photos / name), scene(red))
            rows.append(
                {
                    "image": name,
                    "rel_path": name,
                    "width": 400,
                    "height": 200,
                    "n_boxes": 1,
                    "boxes": json.dumps([[100, 80, 300, 120]]),
                    "group": i,
                    "split": split,
                    "val_half": half,
                }
            )
        self.manifest = pd.DataFrame(rows)
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.models = self.root / "models"
        patches = [
            patch.object(bb.config, "DATA", self.photos),
            patch.object(bb, "EVIDENCE", self.evidence),
            patch.object(predict_plate, "MODEL_DIR", self.models),
            patch.object(ev, "load_manifest", lambda path, verbose=True: self.manifest),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.folder.cleanup()

    def write_evidence(self, kind, c, matrix):
        (self.evidence / "settings.json").write_text(json.dumps({"runs": {"improved": {"kind": kind, "C": c}}}))
        matrix.to_csv(self.evidence / "confusion_improved.csv")

    def test_matching_evidence_saves_the_classifier(self):
        model, kind, c, matrix = bb.rebuild()
        self.write_evidence(kind, c, matrix)
        bb.main()
        saved = joblib.load(self.models / bb.TARGET_NAME)
        self.assertEqual(type(saved), type(model))

    def test_different_evidence_saves_nothing(self):
        model, kind, c, matrix = bb.rebuild()
        other = matrix.copy()
        other.iloc[0, 0] += 5
        self.write_evidence(kind, c, other)
        with self.assertRaises(SystemExit):
            bb.main()
        self.assertFalse((self.models / bb.TARGET_NAME).exists())

    def test_a_different_choice_saves_nothing(self):
        model, kind, c, matrix = bb.rebuild()
        self.write_evidence("forest" if kind != "forest" else "svm_rbf", 99.0, matrix)
        with self.assertRaises(SystemExit):
            bb.main()
        self.assertFalse((self.models / bb.TARGET_NAME).exists())

    def test_missing_photos_are_explained(self):
        with patch.object(bb.config, "DATA", self.root / "nowhere"):
            with self.assertRaises(SystemExit):
                bb.main()


if __name__ == "__main__":
    unittest.main()
