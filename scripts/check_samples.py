import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import predict_plate

SAMPLES = ROOT / "samples"
TOLERANCE = 2.0
SCORE_TOLERANCE = 0.01


def parse_box(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str) and value.strip():
        return json.loads(value)
    return None


def box_difference(first, second):
    if first is None and second is None:
        return 0.0
    if first is None or second is None:
        return float("inf")
    return max(abs(a - b) for a, b in zip(first, second))


def same_score(first, second):
    if pd.isna(first) or second is None:
        return bool(pd.isna(first) and second is None)
    return abs(first - second) <= SCORE_TOLERANCE


def check(photos, expected, finder, classifier, tolerance=TOLERANCE):
    present = {p.name: p for p in predict_plate.photos_in(photos)}
    rows = []
    for _, want in expected.iterrows():
        name = want["photo"]
        row = {"photo": name, "expected_type": want["type"], "found_type": None, "box_difference": None, "ok": False}
        path = present.get(name)
        image = predict_plate.read_photo(path) if path is not None else None
        if image is None:
            row["found_type"] = "photo missing"
            rows.append(row)
            continue
        got = predict_plate.predict(image, finder, classifier)
        difference = box_difference(parse_box(want["box"]), got["box"])
        ok = got["type"] == want["type"] and difference <= tolerance and same_score(want["plate_score"], got["plate_score"])
        row.update(found_type=got["type"], box_difference=difference, ok=bool(ok))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the system on the example photos and compare with the expected outputs.")
    parser.add_argument("--photos", default=str(SAMPLES / "photos"))
    parser.add_argument("--expected", default=str(SAMPLES / "expected" / "predictions.csv"))
    parser.add_argument("--tolerance", type=float, default=TOLERANCE, help="largest allowed difference in a box corner, in pixels")
    args = parser.parse_args(argv)

    expected_file = Path(args.expected)
    if not expected_file.exists():
        raise SystemExit(f"{expected_file} was not found.")
    expected = pd.read_csv(expected_file)
    finder, classifier = predict_plate.load_system()
    table = check(args.photos, expected, finder, classifier, args.tolerance)
    print(table.to_string(index=False))
    good = int(table["ok"].sum())
    print(f"\n{good} of {len(table)} photos give the expected type and box")
    if good != len(table):
        raise SystemExit("Some photos differ from the expected outputs.")


if __name__ == "__main__":
    main()
