import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config
import plate_evalscnd as ev
import plate_type as pt
import predict_plate

EVIDENCE = config.RESULTS / "stage4" / "plate_type"
TARGET_NAME = "baseline_classifier.joblib"


def rebuild():
    manifest = ev.load_manifest(config.RESULTS / "manifest.csv")
    table = pt.plate_table(manifest)
    parts = {name: pt.take(table, name) for name in ("train", "tune", "hold")}
    features = {}
    for name, rows in parts.items():
        started = time.time()
        crops = pt.load_crops_multi(rows, manifest, config.DATA, (pt.CONTEXT,))[pt.CONTEXT]
        features[name] = pt.stack(pt.feature_blocks(crops, rows), pt.FEATURE_GROUPS)[0]
        print(f"{name}: {len(rows)} plates ready in {round(time.time() - started)} s", flush=True)
    labels = {name: rows["label"].to_numpy() for name, rows in parts.items()}
    started = time.time()
    kind, c, scores = pt.choose_model(features["train"], labels["train"], features["tune"], labels["tune"])
    print("chosen on the tune photos:", kind, "C =", c, scores, flush=True)
    model = pt.make_classifier(kind, c).fit(features["train"], labels["train"])
    print(f"trained in {round(time.time() - started)} s", flush=True)
    matrix = pt.confusion(labels["hold"], model.predict(features["hold"]))
    return model, kind, c, matrix


def main():
    if not Path(config.DATA).exists():
        raise SystemExit(f"The photos were not found in {config.DATA}.")
    recorded = json.loads((EVIDENCE / "settings.json").read_text())["runs"]["improved"]
    committed = pd.read_csv(EVIDENCE / "confusion_improved.csv", index_col=0)

    model, kind, c, matrix = rebuild()

    same_choice = kind == recorded["kind"] and c == recorded["C"]
    same_matrix = matrix.to_numpy().tolist() == committed.to_numpy().tolist()
    print("same classifier and C as notebook 11:", same_choice, f"(notebook 11: {recorded['kind']}, C = {recorded['C']})")
    print("same hold confusion matrix as notebook 11:", same_matrix)
    if not (same_choice and same_matrix):
        print("rebuilt matrix")
        print(matrix.to_string())
        print("notebook 11 matrix")
        print(committed.to_string())
        raise SystemExit("The rebuilt classifier does not match notebook 11, so it was not saved.")

    target = predict_plate.MODEL_DIR / TARGET_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target, compress=3)
    print("saved", target, f"({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
