import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config
import plate_evalscnd as ev
import plate_type as pt
import predict_plate

SAMPLES = ROOT / "samples"
PER_CLASS = 2
SEED = 42


def choose(table, per_class=PER_CLASS, seed=SEED):
    hold = pt.take(table, "hold")
    picked = []
    for label in pt.CLASSES:
        rows = hold[hold["label"] == label].drop_duplicates("group")
        picked.append(rows.sample(n=min(per_class, len(rows)), random_state=seed))
    return pd.concat(picked).sort_values(["label", "image"]).reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Copy a few hold photos and save what the system says about them.")
    parser.add_argument("--out", default=str(SAMPLES))
    args = parser.parse_args(argv)
    out = Path(args.out)
    photos, expected = out / "photos", out / "expected"
    if photos.exists() and any(photos.iterdir()):
        raise SystemExit(f"{photos} already holds photos, so the example set was not changed.")
    if not Path(config.DATA).exists():
        raise SystemExit(f"The photos were not found in {config.DATA}.")

    manifest = ev.load_manifest(config.RESULTS / "manifest.csv")
    chosen = choose(pt.plate_table(manifest))
    by_image = manifest.set_index("image")
    photos.mkdir(parents=True, exist_ok=True)
    for name in chosen["image"]:
        shutil.copy2(ev.image_path(config.DATA, by_image.loc[name]), photos / name)

    table = predict_plate.run(photos, expected)
    table = table.drop(columns=["ms"])
    table.insert(1, "true_type", [pt.category_of(name) for name in table["photo"]])
    table.to_csv(expected / "predictions.csv", index=False)
    print(f"{len(table)} example photos in {photos}")
    print(f"expected outputs in {expected}")


if __name__ == "__main__":
    main()
