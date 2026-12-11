import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import cascade_data
import config
import groups
import preprocess

STAGE2_TABLE = {
    "train": (7049, 5847, 7402),
    "val": (1492, 1253, 1587),
    "test": (1584, 1253, 1648),
}
EDIT_PREFIXES = ("boder", "border", "brightness", "rotate", "crop")
BINS = [(0, 0, "0 (same fingerprint)"), (1, 3, "1 to 3"), (4, 6, "4 to 6"), (7, 8, "7 to 8"), (9, 12, "9 to 12"), (13, 64, "13 or more")]


def load_manifest(path):
    frame = pd.read_csv(path)
    frame["box_list"] = frame["boxes"].map(json.loads)
    return frame


def load_audit(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def load_fingerprints(path, images):
    path = Path(path)
    if not path.exists():
        return None
    stored = np.load(path, allow_pickle=True)
    index = {name: k for k, name in enumerate(stored["images"])}
    if any(name not in index for name in images):
        return None
    order = [index[name] for name in images]
    return stored["plain"][order], stored["mirrored"][order]


def stems_of(frame):
    return frame["image"].str.replace(groups.ROBOFLOW_TAIL, "", regex=True).str.lower()


def plate_table(frame):
    rows = []
    for image, group, split, width, height, boxes in zip(frame.image, frame.group, frame.split, frame.width, frame.height, frame.box_list):
        for x1, y1, x2, y2 in boxes:
            rows.append((image, group, split, width, height, x2 - x1, y2 - y1))
    plates = pd.DataFrame(rows, columns=["image", "group", "split", "image_w", "image_h", "w", "h"])
    plates["aspect"] = plates.w / plates.h
    plates["area_fraction"] = plates.w * plates.h / (plates.image_w * plates.image_h)
    plates["scale"] = preprocess.WORK_SIDE / np.maximum(plates.image_w, plates.image_h)
    plates["view"] = [cascade_data.view_of([0, 0, w, h]) or "none" for w, h in zip(plates.w, plates.h)]
    smaller = []
    for view, w, h, scale in zip(plates["view"], plates.w, plates.h, plates.scale):
        if view == "none":
            smaller.append(False)
        else:
            spec = cascade_data.VIEWS[view]
            smaller.append(bool(w * scale < spec["w"] or h * scale < spec["h"]))
    plates["smaller_than_window"] = smaller
    return plates


def judge(said, found, digits=None):
    value = found if digits is None else round(float(found), digits)
    return "match" if value == said else "differs"


def split_table(frame):
    table = frame.groupby("split").agg(images=("image", "size"), groups=("group", "nunique"), plates=("n_boxes", "sum"))
    table = table.reindex(["train", "val", "test"])
    table["share_of_groups_percent"] = (100 * table.groups / frame.group.nunique()).round(1)
    return table


def stage2_claims(frame, audit):
    rows = []

    def add(claim, said, found, digits=None, note=""):
        shown = round(float(found), 3) if isinstance(found, (float, np.floating)) else int(found)
        rows.append({"claim": claim, "stage 2 says": said, "found": shown, "verdict": judge(said, found, digits), "note": note})

    plates = plate_table(frame)
    longer = np.maximum(frame.width, frame.height)
    stems = stems_of(frame)
    keys = frame.image.map(groups.name_key)
    named = keys.notna()
    edited = named & stems.str.startswith(EDIT_PREFIXES)
    n_test = int((frame.roboflow_split == "test").sum())
    leaky = groups.test_images_with_twin(frame)
    sizes = frame.groupby("group").size()
    table = split_table(frame)

    add("images", 10125, len(frame))
    add("plates (reference boxes)", 10637, int(frame.n_boxes.sum()))
    add("median plate area, percent of the image", 2.3, 100 * plates.area_fraction.median(), digits=1)
    add("image size, smallest longer side (pixels)", 100, longer.min(), note="Stage 2 meant the longer side of each image")
    add("image size, largest longer side (pixels)", 5568, longer.max())
    add("images that are 472 x 303, percent", 73, 100 * ((frame.width == 472) & (frame.height == 303)).mean(), digits=0)
    add("images whose name starts with CarLongPlate (about)", 4900, int(stems.str.startswith("carlongplate").sum()), digits=-2)
    add("images whose name starts with xemay (about)", 2700, int(stems.str.startswith("xemay").sum()), digits=-2)
    add("edited copies found by file name", 482, int(edited.sum()))
    add("source photographs behind the named pictures", 127, int(keys[named].nunique()), note=f"{int((named & ~edited).sum())} of the originals are themselves in the dataset")
    add("Roboflow test images", 1020, n_test)
    add("... of them with a twin in train or valid", 255, leaky)
    add("... same, percent", 25.0, 100 * leaky / n_test, digits=1)
    add("groups in total", 8353, frame.group.nunique())
    add("groups with two or more images", 946, int((sizes >= 2).sum()))
    add("images inside those groups", 2718, int(sizes[sizes >= 2].sum()))
    for split, (images, group_count, plate_count) in STAGE2_TABLE.items():
        add(f"Table 1, {split}: images", images, table.loc[split, "images"], note="Stage 2 Table 1 differs from the manifest")
        add(f"Table 1, {split}: groups", group_count, table.loc[split, "groups"])
        add(f"Table 1, {split}: plates", plate_count, table.loc[split, "plates"], note="Stage 2 Table 1 differs from the manifest")
    for split, said in (("train", 70), ("val", 15), ("test", 15)):
        add(f"share of groups in {split}, percent", said, table.loc[split, "share_of_groups_percent"], digits=0)
    if audit is not None:
        add("unreadable image files", 0, int((~audit.readable).sum()))
        add("invalid boxes", 0, int(audit.n_invalid_boxes.sum()), note="boxes sticking out of the image by 1 pixel, clipped in notebook 02")
    return pd.DataFrame(rows, dtype=object)


def leakage_checks(frame, audit):
    rows = []

    def add(check, found, expected=0):
        rows.append({"check": check, "found": int(found), "expected": expected, "result": "pass" if found == expected else "FAIL"})

    spread = frame.groupby("group").split.nunique()
    add("groups that appear in more than one split", (spread > 1).sum())
    keys = frame.image.map(groups.name_key)
    named = frame[keys.notna()].assign(key=keys[keys.notna()])
    add("name numbers that appear in more than one split", (named.groupby("key").split.nunique() > 1).sum())
    if audit is not None and "md5" in audit:
        merged = frame[["image", "split"]].merge(audit[["image", "md5"]], on="image")
        add("identical files that appear in more than one split", (merged.groupby("md5").split.nunique() > 1).sum())
    add("image names listed twice", frame.image.duplicated().sum())
    if "val_half" in frame:
        val = frame[frame.split == "val"]
        halves = val.groupby("group").val_half.nunique()
        add("validation groups that appear in both halves", (halves > 1).sum())
        add("validation images without a half", (~val.val_half.isin(["tune", "hold"])).sum())
        add("non-validation images with a half", (~frame[frame.split != "val"].val_half.isna()).sum())
    outside = 0
    for boxes, width, height in zip(frame.box_list, frame.width, frame.height):
        for x1, y1, x2, y2 in boxes:
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
                outside += 1
    add("boxes outside their image or empty", outside)
    add("images whose plate count differs from the box list", (frame.n_boxes != frame.box_list.map(len)).sum())
    return pd.DataFrame(rows)


def shape_tables(plates):
    percentiles = plates.aspect.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2)
    percentiles.index = [f"aspect, {int(q * 100)}th percentile" for q in percentiles.index]
    views = plates.groupby("view").agg(
        plates=("aspect", "size"),
        median_aspect=("aspect", "median"),
        smaller_than_window=("smaller_than_window", "sum"),
    )
    views["share_of_plates_percent"] = (100 * views.plates / len(plates)).round(1)
    views["smaller_than_window_percent"] = (100 * views.smaller_than_window / views.plates).round(1)
    views["median_aspect"] = views.median_aspect.round(2)
    ceiling = plates[plates["view"] != "none"]
    overall = pd.DataFrame(
        {
            "plates": [len(plates)],
            "outside_both_windows": [int((plates["view"] == "none").sum())],
            "smaller_than_window": [int(ceiling.smaller_than_window.sum())],
            "recall_ceiling_percent": [round(100 * (1 - (len(plates) - len(ceiling) + ceiling.smaller_than_window.sum()) / len(plates)), 1)],
        }
    )
    return percentiles.to_frame("value"), views, overall


def nearest_distances(plain, mirrored, rows, others, chunk=400):
    best = np.full(len(rows), 99, dtype=np.int16)
    partner = np.zeros(len(rows), dtype=np.int64)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        straight = groups.differing_bits(plain[part], plain[others])
        flipped = groups.differing_bits(plain[part], mirrored[others])
        closest = np.minimum(straight, flipped)
        best[start:start + chunk] = np.rint(closest.min(axis=1)).astype(np.int16)
        partner[start:start + chunk] = others[closest.argmin(axis=1)]
    return best, partner


def bin_counts(distances):
    return {label: int(((distances >= low) & (distances <= high)).sum()) for low, high, label in BINS}


def nearest_other_split(frame, plain, mirrored):
    comparisons = {
        "our test vs our train+val": ("split", ["test"], ["train", "val"]),
        "our val vs our train": ("split", ["val"], ["train"]),
        "Roboflow test vs Roboflow train+valid": ("roboflow_split", ["test"], ["train", "valid"]),
    }
    table, near = {}, []
    for name, (column, left, right) in comparisons.items():
        rows = np.flatnonzero(frame[column].isin(left).to_numpy())
        others = np.flatnonzero(frame[column].isin(right).to_numpy())
        best, partner = nearest_distances(plain, mirrored, rows, others)
        table[name] = bin_counts(best)
        if column == "split":
            for k in np.argsort(best)[:25]:
                if best[k] > 3:
                    near.append({"comparison": name, "image": frame.image[rows[k]], "closest_image": frame.image[partner[k]], "bits": int(best[k])})
    return pd.DataFrame(table).T, pd.DataFrame(near)


def same_partition(first, second):
    pairs = len(set(zip(first, second)))
    return pairs == len(set(first)) == len(set(second))


def regroup_check(frame, plain, mirrored):
    pairs = groups.find_pairs(plain, mirrored)
    limit, labels, history = groups.choose_limit(len(frame), pairs)
    n_groups, merged, keys = groups.merge_by_name(frame.image, labels)
    rebuilt = frame[["image"]].copy()
    rebuilt["group"] = merged
    split = groups.split_by_group(merged)
    rebuilt["split"] = split
    halves = groups.validation_halves(rebuilt)
    result = {
        "bits_limit_found": int(limit),
        "groups_rebuilt": int(n_groups),
        "groups_in_manifest": int(frame.group.nunique()),
        "same_grouping": bool(same_partition(merged, frame.group.to_numpy())),
        "same_split": bool((split == frame.split.to_numpy()).all()),
    }
    if "val_half" in frame:
        known = frame.val_half.fillna("").to_numpy()
        result["same_validation_halves"] = bool((halves == known).all())
    return result


def write_report(out, sections):
    text = "\n\n".join(f"== {title} ==\n{body}" for title, body in sections)
    (out / "verify_report.txt").write_text(text, encoding="utf-8")
    return text


def run(manifest_path, audit_path, fingerprint_path, out, regroup=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frame = load_manifest(manifest_path)
    audit = load_audit(audit_path)
    plates = plate_table(frame)
    claims = stage2_claims(frame, audit)
    checks = leakage_checks(frame, audit)
    splits = split_table(frame)
    percentiles, views, ceiling = shape_tables(plates)
    claims.to_csv(out / "claims.csv", index=False)
    checks.to_csv(out / "leakage_checks.csv", index=False)
    splits.to_csv(out / "splits.csv")
    views.to_csv(out / "plate_shapes.csv")
    percentiles.to_csv(out / "aspect_percentiles.csv")
    ceiling.to_csv(out / "recall_ceiling.csv", index=False)

    sections = [
        ("Stage 2 claims against the real manifest", claims.to_string(index=False)),
        ("Leakage and consistency checks", checks.to_string(index=False)),
        ("Splits (images, groups, plates)", splits.to_string()),
        ("Plate shape", percentiles.to_string()),
        ("Plates by cascade window", views.to_string()),
        ("Plates a cascade cannot find (outside both windows, or smaller than the window at 640 px)", ceiling.to_string(index=False)),
    ]
    summary = {
        "claims_matching": int((claims.verdict == "match").sum()),
        "claims_differing": claims[claims.verdict == "differs"]["claim"].tolist(),
        "checks_failed": checks[checks.result == "FAIL"]["check"].tolist(),
    }

    prints = load_fingerprints(fingerprint_path, frame.image.tolist())
    if prints is None:
        sections.append(("Fingerprint checks", "skipped: fingerprints.npz not found or not matching the manifest"))
    else:
        plain, mirrored = prints
        nearest, near = nearest_other_split(frame, plain, mirrored)
        nearest.to_csv(out / "nearest_other_split.csv")
        near.to_csv(out / "near_miss_pairs.csv", index=False)
        sections.append(("Closest picture in another split, by fingerprint bits (rows: pictures counted by their closest distance)", nearest.to_string()))
        close = int(nearest.loc["our test vs our train+val", [BINS[0][2], BINS[1][2]]].sum())
        summary["our_test_images_within_3_bits_of_train_or_val"] = close
        summary["roboflow_test_images_within_3_bits_of_train_or_valid"] = int(nearest.loc["Roboflow test vs Roboflow train+valid", [BINS[0][2], BINS[1][2]]].sum())
        if regroup:
            rebuilt = regroup_check(frame, plain, mirrored)
            summary["regroup"] = rebuilt
            sections.append(("Rebuilding the groups and split from the fingerprints", pd.Series(rebuilt).to_string()))

    sections.append(("Summary", json.dumps(summary, indent=2)))
    (out / "verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = write_report(out, sections)
    return text, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(config.RESULTS / "manifest.csv"))
    parser.add_argument("--audit", default=str(config.OUT / "audit" / "inspection.csv"))
    parser.add_argument("--fingerprints", default=str(config.OUT / "groups" / "fingerprints.npz"))
    parser.add_argument("--out", default=str(config.RESULTS / "verify"))
    parser.add_argument("--skip-regroup", action="store_true")
    args = parser.parse_args()
    text, summary = run(args.manifest, args.audit, args.fingerprints, args.out, regroup=not args.skip_regroup)
    print(text)
    failed = bool(summary["checks_failed"]) or ("regroup" in summary and not (summary["regroup"]["same_grouping"] and summary["regroup"]["same_split"]))
    print("\nRESULT:", "something needs a look" if failed else "all checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
