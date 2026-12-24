import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config
import detector
import plate_evalscnd as ev
import plate_pipeline as pp
import plate_type as pt
import predict_plate

SEED = 42
BASELINE = "Stage 3 detector (baseline)"
FINAL = "final system"
FREEZE_TAG = "stage5-freeze"
FINAL_FOLDER = config.RESULTS / "stage5" / "final_test"
REHEARSAL_FOLDER = config.OUT / "stage5_rehearsal"
BASELINE_CLASSIFIER = predict_plate.MODEL_DIR / "baseline_classifier.joblib"
COMMITTED = config.RESULTS / "stage4" / "plate_pipeline"
CHUNK = 100


def run_git(*args):
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return done.returncode, done.stdout.strip()


def check_freeze(run=run_git):
    head_code, head = run("rev-parse", "HEAD")
    tag_code, tagged = run("rev-parse", f"{FREEZE_TAG}^{{commit}}")
    if head_code != 0 or tag_code != 0:
        raise SystemExit(f"The tag {FREEZE_TAG} does not exist yet. Freeze the system first.")
    if head != tagged:
        raise SystemExit(f"The files have changed since the tag {FREEZE_TAG}. Go back to the frozen commit.")
    _, changed = run("status", "--porcelain", "--", "src", "models")
    if changed:
        raise SystemExit("Files in src or models differ from the frozen commit.")
    return head


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_share_change(first, second, groups, n=pt.N_BOOTSTRAP, seed=SEED, level=0.95):
    first, second, groups = (np.asarray(v) for v in (first, second, groups))
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n):
        picked = np.concatenate([members[g] for g in rng.choice(unique, size=len(unique), replace=True)])
        gaps.append(second[picked].mean() - first[picked].mean())
    tail = (1 - level) / 2
    low, high = float(np.quantile(gaps, tail)), float(np.quantile(gaps, 1 - tail))
    return {
        "change": round(float(second.mean() - first.mean()), 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def group_interval(statistic, arrays, groups, n=pt.N_BOOTSTRAP, seed=SEED, level=0.95):
    arrays = [np.asarray(a) for a in arrays]
    groups = np.asarray(groups)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        picked = np.concatenate([members[g] for g in rng.choice(unique, size=len(unique), replace=True)])
        values.append(statistic(*[a[picked] for a in arrays]))
    tail = (1 - level) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))


def box_scores(found, located, plates):
    hits = float(np.asarray(located).sum())
    sent = float(np.asarray(found).sum())
    wanted = float(np.asarray(plates).sum())
    precision = hits / sent if sent else 0.0
    recall = hits / wanted if wanted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return precision, recall, f1


def box_f1_only(found, located, plates):
    return box_scores(found, located, plates)[2]


def box_f1_change(base, final):
    arrays = [base["found"], base["located"], base["plates"], final["found"], final["located"], final["plates"]]
    change = box_f1_only(final["found"], final["located"], final["plates"]) - box_f1_only(base["found"], base["located"], base["plates"])

    def difference(base_found, base_located, base_plates, final_found, final_located, final_plates):
        return box_f1_only(final_found, final_located, final_plates) - box_f1_only(base_found, base_located, base_plates)

    low, high = group_interval(difference, arrays, final["group"])
    return {"change": round(change, 4), "ci_low": round(low, 4), "ci_high": round(high, 4), "excludes_zero": bool(low > 0 or high < 0)}


def right_type(table):
    return (table["true"] == table["predicted"]).to_numpy()


def changes_table(runs):
    base, final = runs[BASELINE], runs[FINAL]
    if not (base["image"].to_numpy() == final["image"].to_numpy()).all():
        raise ValueError("the two systems must be scored on the same photos in the same order")
    truth, groups = final["true"].to_numpy(), final["group"].to_numpy()
    rows = []
    for view, without in (("5 classes", None), ("4 classes", pt.SMALL_CLASS)):
        change = pt.paired_change(truth, base["predicted"].to_numpy(), final["predicted"].to_numpy(), groups, without=without)
        rows.append({"measure": f"macro F1, {view}", **change})
    pairs = (
        ("share located", base["located"].to_numpy(), final["located"].to_numpy()),
        ("accuracy", right_type(base), right_type(final)),
        ("located and right type", base["located"].to_numpy() & right_type(base), final["located"].to_numpy() & right_type(final)),
    )
    for name, before, after in pairs:
        rows.append({"measure": name, **paired_share_change(before, after, groups)})
    rows.append({"measure": "box F1", **box_f1_change(base, final)})
    return pd.DataFrame(rows)


def summary_table(runs, device):
    rows = []
    for name, table in runs.items():
        row = pp.summarise(name, table)
        row["located_and_right_type"] = round(float((table["located"] & (table["true"] == table["predicted"])).mean()), 4)
        precision, recall, f1 = box_scores(table["found"], table["located"], table["plates"])
        low, high = group_interval(box_f1_only, [table["found"], table["located"], table["plates"]], table["group"])
        row.update(box_precision=round(precision, 4), box_recall=round(recall, 4), box_f1=round(f1, 4), box_f1_ci_low=round(low, 4), box_f1_ci_high=round(high, 4))
        row["device"] = device
        rows.append(row)
    return pd.DataFrame(rows)


def run_in_chunks(rows, manifest, data_dir, finder, model, allow_test, label):
    parts = []
    for start in range(0, len(rows), CHUNK):
        parts.append(pp.run_pipeline(rows.iloc[start:start + CHUNK], manifest, data_dir, finder, model, allow_test=allow_test))
        print(f"{label}: {min(start + CHUNK, len(rows))} of {len(rows)} photos", flush=True)
    table = pd.concat(parts, ignore_index=True)
    table["plates"] = table["image"].map(manifest.set_index("image")["n_boxes"]).astype(int)
    return table


def agreement_with_committed(runs, folder=COMMITTED):
    found = {}
    for name, file in ((FINAL, "per_image.csv"), (BASELINE, "per_image_baseline.csv")):
        before = pd.read_csv(Path(folder) / file).set_index("image")
        now = runs[name].set_index("image")
        shared = now.index.intersection(before.index)
        same = (now.loc[shared, "predicted"] == before.loc[shared, "predicted"]) & (now.loc[shared, "located"] == before.loc[shared, "located"])
        found[name] = (int(same.sum()), len(shared))
    return found


def examples_figure(table, manifest, data_dir, path):
    right = table["true"] == table["predicted"]
    shown = pd.concat(
        [
            table[right].sample(n=min(4, int(right.sum())), random_state=SEED),
            table[~right].sample(n=min(4, int((~right).sum())), random_state=SEED),
        ]
    )
    by_image = manifest.set_index("image")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, row) in zip(axes.ravel(), shown.iterrows()):
        image = pt.read_image(by_image, row["image"], data_dir)
        ax.imshow(pp.draw_result(image, row, json.loads(by_image.loc[row["image"], "boxes"])))
        ok = row["true"] == row["predicted"]
        ax.set_title(f"true {row['true']}\npredicted {row['predicted']}", fontsize=9, color="green" if ok else "red")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_results(runs, manifest, data_dir, folder, device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    runs[FINAL].to_csv(folder / "per_image.csv", index=False)
    runs[BASELINE].to_csv(folder / "per_image_baseline.csv", index=False)
    summary = summary_table(runs, device)
    summary.to_csv(folder / "summary.csv", index=False)
    changes = changes_table(runs)
    changes.to_csv(folder / "paired_changes.csv", index=False)
    per_class = pd.concat([pt.per_class(t["true"], t["predicted"]).assign(system=n) for n, t in runs.items()], ignore_index=True)
    per_class.to_csv(folder / "per_class.csv", index=False)
    pp.confusion_with_missing(runs[FINAL]).to_csv(folder / "confusion.csv")
    pp.confusion_with_missing(runs[BASELINE]).to_csv(folder / "confusion_baseline.csv")
    located = pd.DataFrame({n: t.groupby("true")["located"].mean() for n, t in runs.items()}).reindex(pt.CLASSES).round(3)
    located.to_csv(folder / "located_by_class.csv")
    final = runs[FINAL]
    final[final["true"] != final["predicted"]].to_csv(folder / "failures.csv", index=False)
    examples_figure(final, manifest, data_dir, folder / "examples.png")
    return summary, changes


def settings_record(part, rows, commit):
    system = json.loads((predict_plate.MODEL_DIR / predict_plate.SYSTEM_NAME).read_text())
    baseline = json.loads((config.RESULTS / "baseline" / "settings.json").read_text())
    tracked = [
        predict_plate.MODEL_DIR / predict_plate.SCORER_NAME,
        predict_plate.MODEL_DIR / predict_plate.CLASSIFIER_NAME,
        predict_plate.MODEL_DIR / predict_plate.SYSTEM_NAME,
        BASELINE_CLASSIFIER,
        config.MODELS / "cascade_wide.xml",
        config.MODELS / "cascade_square.xml",
        config.RESULTS / "manifest.csv",
    ]
    return {
        "part": part,
        "photos": int(len(rows)),
        "groups": int(rows["group"].nunique()),
        "seed": SEED,
        "frozen_commit": commit,
        "freeze_tag": FREEZE_TAG if commit else None,
        "final_system": system,
        "baseline_detector": {k: baseline[k] for k in ("scale_factor", "min_neighbors", "work_side")},
        "baseline_classifier": "notebook 11 classifier, trained on annotated train plates only",
        "box_choice": "highest score after cleaning and NMS, no score threshold",
        "located_if_iou_at_least": pp.IOU_LOCATED,
        "box_scores": "one predicted box per photo, a hit when it overlaps an annotated plate with IoU of at least 0.5, precision over photos with a box, recall over all annotated plates in the photos",
        "bootstrap": {"resamples": pt.N_BOOTSTRAP, "seed": SEED, "level": 0.95, "unit": "whole groups"},
        "sha256": {p.name: file_hash(p) for p in tracked},
        "device": f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "date": time.strftime("%Y-%m-%d"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare the baseline and the final system on one part of the photos.")
    parser.add_argument("--part", required=True, choices=["tune", "hold", "test"])
    parser.add_argument("--final", action="store_true", help="needed for the test photos, which are used once after the freeze")
    parser.add_argument("--limit", type=int, default=0, help="only the first N photos (a quick trial, never on the test photos)")
    parser.add_argument("--out", default=None, help="folder for the result files")
    args = parser.parse_args(argv)

    test = args.part == "test"
    commit = None
    if test:
        if not args.final:
            raise SystemExit("The test photos need --final. They are used once, after the freeze.")
        if args.limit:
            raise SystemExit("--limit cannot be used on the test photos.")
        if (FINAL_FOLDER / "summary.csv").exists():
            raise SystemExit(f"The test photos were already used once, see {FINAL_FOLDER}.")
        commit = check_freeze()
    folder = Path(args.out) if args.out else (FINAL_FOLDER if test else REHEARSAL_FOLDER / args.part)

    if not Path(config.DATA).exists():
        raise SystemExit(f"The photos were not found in {config.DATA}.")
    if not BASELINE_CLASSIFIER.exists():
        raise SystemExit(f"{BASELINE_CLASSIFIER.name} is missing. Run scripts/build_baseline_classifier.py first.")

    manifest = ev.load_manifest(config.RESULTS / "manifest.csv")
    rows = pt.take(pt.plate_table(manifest, allow_test=test), args.part, allow_test=test)
    if args.limit:
        rows = rows.iloc[: args.limit]

    base_settings = json.loads((config.RESULTS / "baseline" / "settings.json").read_text())
    cascades = {"wide": config.MODELS / "cascade_wide.xml", "square": config.MODELS / "cascade_square.xml"}
    baseline_detector = detector.CascadeDetector(cascades, base_settings["scale_factor"], base_settings["min_neighbors"], base_settings["work_side"])
    baseline_classifier = joblib.load(BASELINE_CLASSIFIER)
    finder, classifier = predict_plate.load_system()

    runs = {
        BASELINE: run_in_chunks(rows, manifest, config.DATA, baseline_detector, baseline_classifier, test, BASELINE),
        FINAL: run_in_chunks(rows, manifest, config.DATA, finder, classifier, test, FINAL),
    }
    record = settings_record(args.part, rows, commit)
    summary, changes = save_results(runs, manifest, config.DATA, folder, record["device"])
    (folder / "settings.json").write_text(json.dumps(record, indent=2))

    show = ["method", "plates", "share_with_a_box", "share_located", "box_precision", "box_recall", "box_f1", "accuracy", "macro_f1", "macro_f1_4", "located_and_right_type", "ms_per_image"]
    print()
    print(summary[show].to_string(index=False))
    print()
    print(changes.to_string(index=False))
    if args.part == "hold":
        for name, (same, total) in agreement_with_committed(runs).items():
            print(f"{name}: same box and type as the committed Stage 4 results on {same} of {total} photos")
    print(f"files saved in {folder}")


if __name__ == "__main__":
    main()
