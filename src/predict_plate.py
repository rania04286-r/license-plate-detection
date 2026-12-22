"""Run the full plate type system on new photos.

Step 1, once, after notebook 13 has run:
    python src/predict_plate.py --export
    (copies the trained plate scorer and type classifier from outputs/ into models/plate_type/,
    which is committed, so the system runs on any computer with the repository)

Step 2, on any photo or folder of photos:
    python src/predict_plate.py path/to/photo.jpg
    python src/predict_plate.py path/to/folder --out path/to/results

For each photo it finds the plate, names its type, prints the answer and saves the photo with
the box and type drawn on it, plus predictions.csv with one row per photo.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import plate_finder as pf
import plate_pipeline as pp

MODEL_DIR = config.MODELS / "plate_type"
SCORER_NAME = "plate_scorer.joblib"
CLASSIFIER_NAME = "type_classifier.joblib"
SYSTEM_NAME = "system.json"
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CASCADES = {"wide": "cascade_wide.xml", "square": "cascade_square.xml"}


def export_models(cache=config.OUT / "plate_type", evidence=config.RESULTS / "stage4" / "plate_pipeline", model_dir=MODEL_DIR):
    """Copies the models that notebook 13 chose on tune into models/plate_type/."""
    settings = json.loads((Path(evidence) / "settings.json").read_text())
    chosen = settings["type_classifier"]["chosen_on_tune"]
    if chosen.startswith("retrained"):
        classifier = pickle.loads((Path(cache) / "classifier_with_shifted_boxes.pkl").read_bytes())
    else:
        classifier = pickle.loads((Path(cache) / "models.pkl").read_bytes())["improved"]
    scorer = pickle.loads((Path(cache) / "plate_finder_scorer.pkl").read_bytes())
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scorer, model_dir / SCORER_NAME, compress=3)
    joblib.dump(classifier, model_dir / CLASSIFIER_NAME, compress=3)
    system = {
        "sides": settings["cascades"]["sides"],
        "scale_factor": settings["cascades"]["scale_factor"],
        "min_neighbors": settings["cascades"]["min_neighbors"],
        "red_areas": bool(settings.get("red_areas", {}).get("kept_on_tune", False)),
        "plate_scorer": settings["plate_scorer"]["chosen_on_tune"],
        "type_classifier": chosen,
        "classes": {
            "car": "Vietnamese one-row (long) plate",
            "motorbike": "Vietnamese two-row plate",
            "military": "Vietnamese red military plate",
            "diplomatic": "Vietnamese diplomatic plate (very few examples, rarely predicted)",
            "foreign": "any plate that is not Vietnamese",
        },
    }
    (model_dir / SYSTEM_NAME).write_text(json.dumps(system, indent=2))
    return model_dir


def load_system(model_dir=MODEL_DIR, cascade_dir=config.MODELS):
    model_dir = Path(model_dir)
    if not (model_dir / SCORER_NAME).exists():
        raise FileNotFoundError(f"no saved models in {model_dir}: run notebook 13, then python src/predict_plate.py --export")
    system = json.loads((model_dir / SYSTEM_NAME).read_text())
    cascades = {name: Path(cascade_dir) / file for name, file in CASCADES.items()}
    candidates = pf.CandidateFinder(cascades, system["sides"], system["scale_factor"], system["min_neighbors"])
    if system.get("red_areas"):
        candidates = pf.CombinedCandidates({"cascade": candidates, "red": pf.RedCandidates()})
    finder = pf.PlateFinder(candidates, joblib.load(model_dir / SCORER_NAME))
    return finder, joblib.load(model_dir / CLASSIFIER_NAME)


def read_photo(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def photos_in(path):
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_TYPES)
    return [path]


def predict(image, finder, classifier):
    started = time.perf_counter()
    height, width = image.shape[:2]
    box = pp.top_box(finder(image), width, height)
    if box is None:
        plate_type, kept, score = pp.NO_PLATE, None, None
    else:
        plate_type, kept, score = pp.classify_box(image, box, classifier), [round(v, 1) for v in box[:4]], round(box[4], 3)
    return {"type": plate_type, "box": kept, "plate_score": score, "ms": round((time.perf_counter() - started) * 1000, 1)}


def draw(image, result):
    shown = image.copy()
    if result["box"] is None:
        cv2.putText(shown, pp.NO_PLATE, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return shown
    x1, y1, x2, y2 = [int(v) for v in result["box"]]
    thick = max(2, image.shape[1] // 300)
    cv2.rectangle(shown, (x1, y1), (x2, y2), config.PLATE_COLOUR, thick)
    cv2.putText(shown, result["type"], (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, image.shape[1] / 1200), config.PLATE_COLOUR, thick)
    return shown


def run(photos, out, model_dir=MODEL_DIR):
    finder, classifier = load_system(model_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in photos_in(photos):
        image = read_photo(path)
        if image is None:
            print(f"{path.name}: could not read this file")
            continue
        result = predict(image, finder, classifier)
        cv2.imencode(".jpg", draw(image, result))[1].tofile(str(out / f"{path.stem}_result.jpg"))
        rows.append({"photo": path.name, **result})
        print(f"{path.name}: {result['type']}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "predictions.csv", index=False)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find the licence plate in each photo and name its type.")
    parser.add_argument("photos", nargs="?", help="a photo or a folder of photos")
    parser.add_argument("--out", default=str(config.OUT / "predictions"), help="folder for the marked photos and predictions.csv")
    parser.add_argument("--export", action="store_true", help="copy the models chosen in notebook 13 into models/plate_type/")
    args = parser.parse_args(argv)
    if args.export:
        print("saved the models in", export_models())
    if args.photos:
        table = run(args.photos, args.out)
        print(len(table), "photos | results in", args.out)
    elif not args.export:
        parser.print_help()


if __name__ == "__main__":
    main()
