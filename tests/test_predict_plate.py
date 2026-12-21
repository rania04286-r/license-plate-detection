import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import plate_finder as pf
import plate_pipeline as pp
import predict_plate as pr


def red_scene():
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    image[80:120, 100:300] = (40, 30, 200)
    return image


def tiny_models():
    width = pf.describe_boxes(red_scene(), [[100, 80, 300, 120]]).shape[1]
    rng = np.random.default_rng(0)
    scorer = LogisticRegression(max_iter=200).fit(rng.normal(size=(20, width)), [0, 1] * 10)
    classifier = LogisticRegression(max_iter=200).fit(rng.normal(size=(20, width - pf.POSITION_COLUMNS)), ["car", "military"] * 10)
    return scorer, classifier


def notebook_13_outputs(folder, chosen="retrained with shifted boxes"):
    cache, evidence = Path(folder) / "cache", Path(folder) / "evidence"
    cache.mkdir()
    evidence.mkdir()
    scorer, classifier = tiny_models()
    (cache / "plate_finder_scorer.pkl").write_bytes(pickle.dumps(scorer))
    (cache / "classifier_with_shifted_boxes.pkl").write_bytes(pickle.dumps(classifier))
    (cache / "models.pkl").write_bytes(pickle.dumps({"improved": classifier}))
    settings = {
        "cascades": {"sides": [640, 1280], "scale_factor": 1.2, "min_neighbors": 1},
        "red_areas": {"kept_on_tune": True},
        "plate_scorer": {"chosen_on_tune": "boosting"},
        "type_classifier": {"chosen_on_tune": chosen},
    }
    (evidence / "settings.json").write_text(json.dumps(settings))
    return cache, evidence


class NoPlate:
    def __call__(self, image):
        return []


class Export(unittest.TestCase):
    def test_writes_the_chosen_models(self):
        with tempfile.TemporaryDirectory() as folder:
            cache, evidence = notebook_13_outputs(folder)
            out = pr.export_models(cache, evidence, Path(folder) / "models")
            for name in (pr.SCORER_NAME, pr.CLASSIFIER_NAME, pr.SYSTEM_NAME):
                self.assertTrue((out / name).exists())
            system = json.loads((out / pr.SYSTEM_NAME).read_text())
            self.assertEqual(system["sides"], [640, 1280])
            self.assertEqual(system["type_classifier"], "retrained with shifted boxes")
            self.assertTrue(system["red_areas"])
            finder, _ = pr.load_system(out)
            self.assertEqual(set(pf.as_sources(finder.candidates)), {"cascade", "red"})

    def test_missing_models_explain_what_to_do(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                pr.load_system(folder)


class Predict(unittest.TestCase):
    def test_no_plate(self):
        _, classifier = tiny_models()
        result = pr.predict(red_scene(), NoPlate(), classifier)
        self.assertEqual(result["type"], pp.NO_PLATE)
        self.assertIsNone(result["box"])
        self.assertEqual(pr.draw(red_scene(), result).shape, (200, 400, 3))

    def test_photos_in_a_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a.jpg", "b.PNG", "notes.txt"):
                (Path(folder) / name).write_bytes(b"")
            self.assertEqual([p.name for p in pr.photos_in(folder)], ["a.jpg", "b.PNG"])
            self.assertIsNone(pr.read_photo(Path(folder) / "a.jpg"))

    def test_runs_on_a_folder_with_the_real_cascades(self):
        with tempfile.TemporaryDirectory() as folder:
            cache, evidence = notebook_13_outputs(folder)
            model_dir = pr.export_models(cache, evidence, Path(folder) / "models")
            photos = Path(folder) / "photos"
            photos.mkdir()
            cv2.imwrite(str(photos / "scene.jpg"), red_scene())
            table = pr.run(photos, Path(folder) / "out", model_dir)
            self.assertEqual(len(table), 1)
            self.assertIn(table["type"].iloc[0], ("car", "military", pp.NO_PLATE))
            self.assertTrue((Path(folder) / "out" / "predictions.csv").exists())
            self.assertTrue((Path(folder) / "out" / "scene_result.jpg").exists())


if __name__ == "__main__":
    unittest.main()
