import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

import features
import plate_evalscnd as ev

CLASSES = ("car", "motorbike", "military", "diplomatic", "foreign")
NAME_TAIL = re.compile(r"[._-]?(?:jpg|jpeg|png)\.rf\.[0-9a-f]{32}\.(?:jpg|jpeg|png)$", re.I)
PATTERNS = (
    ("military", re.compile(r"^(?:boder|border|brightness|rotate|crop)?quandoi\d+$", re.I)),
    ("diplomatic", re.compile(r"^(?:boder|border|brightness|rotate|crop)?ngoaigiao\d+$", re.I)),
    ("motorbike", re.compile(r"^xemay(?:bigplate)?\d+$", re.I)),
    ("car", re.compile(r"^carlongplate(?:gen)?\d+$", re.I)),
)
CROP_SIZE = (96, 48)
CONTEXT = 0.05
SEED = 42
FEATURE_GROUPS = ("colour", "shape", "hog", "lbp")
COLOUR_NAMES = ("red", "white", "yellow", "blue", "dark")
STRIPS = 3
N_BOOTSTRAP = 1000
SMALL_CLASS = "diplomatic"


def stem_of(image_name):
    return NAME_TAIL.sub("", image_name)


def category_of(image_name):
    stem = stem_of(image_name)
    for label, pattern in PATTERNS:
        if pattern.match(stem):
            return label
    return "foreign"


def largest_box(boxes):
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def part_of(row):
    return row["val_half"] if row["split"] == "val" else row["split"]


def plate_table(manifest, allow_test=False):
    rows = manifest[manifest["n_boxes"] >= 1]
    if not allow_test:
        rows = rows[rows["split"] != "test"]
    table = []
    for _, row in rows.iterrows():
        box = largest_box(json.loads(row["boxes"]))
        table.append(
            {
                "image": row["image"],
                "label": category_of(row["image"]),
                "split": row["split"],
                "part": part_of(row),
                "group": row["group"],
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
                "width": row["width"],
                "height": row["height"],
            }
        )
    return pd.DataFrame(table)


def take(table, part, allow_test=False):
    if part == "test" and not allow_test:
        raise PermissionError("The test set is locked until the final evaluation (Stage 5).")
    rows = table[table["part"] == part].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"no plates in part {part!r}")
    return rows


def crop_plate(image_bgr, box, size=CROP_SIZE, context=CONTEXT):
    x1, y1, x2, y2 = [int(round(v)) for v in features.context_box(box, image_bgr.shape, context)]
    region = image_bgr[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]
    if region.size == 0:
        region = np.zeros((2, 2, 3), dtype=np.uint8)
    return cv2.resize(region, size, interpolation=cv2.INTER_AREA)


def read_image(manifest_rows, image_name, data_dir):
    image = cv2.imread(str(ev.image_path(data_dir, manifest_rows.loc[image_name])))
    if image is None:
        raise FileNotFoundError(image_name)
    return image


def box_of(row):
    return [row["x1"], row["y1"], row["x2"], row["y2"]]


def load_crops(rows, manifest, data_dir, size=CROP_SIZE, context=CONTEXT, transform=None):
    return load_crops_multi(rows, manifest, data_dir, (context,), size, transform)[context]


def load_crops_multi(rows, manifest, data_dir, contexts, size=CROP_SIZE, transform=None):
    by_image = manifest.set_index("image")
    crops = {c: [] for c in contexts}
    for _, row in rows.iterrows():
        image = read_image(by_image, row["image"], data_dir)
        if transform is not None:
            image = transform(image)
        for c in contexts:
            crops[c].append(crop_plate(image, box_of(row), size, c))
    return {c: np.stack(found) for c, found in crops.items()}


def colour_masks(crop_bgr):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    vivid = (sat >= 90) & (val >= 70)
    return {
        "red": vivid & ((hue <= 10) | (hue >= 165)),
        "white": (sat < 50) & (val >= 150),
        "yellow": vivid & (hue >= 18) & (hue <= 35),
        "blue": vivid & (hue >= 95) & (hue <= 130),
        "dark": val < 60,
    }


def colour_vector(crop_bgr):
    masks = colour_masks(crop_bgr)
    width = crop_bgr.shape[1]
    parts = []
    for i in range(STRIPS):
        columns = slice(i * width // STRIPS, (i + 1) * width // STRIPS)
        parts.extend(masks[name][:, columns].mean() for name in COLOUR_NAMES)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue = cv2.calcHist([hsv], [0], (hsv[..., 1] >= 60).astype(np.uint8), [12], [0, 180]).ravel()
    sat = cv2.calcHist([hsv], [1], None, [4], [0, 256]).ravel()
    val = cv2.calcHist([hsv], [2], None, [4], [0, 256]).ravel()
    pixels = float(crop_bgr.shape[0] * crop_bgr.shape[1])
    return np.concatenate([np.array(parts), hue / pixels, sat / pixels, val / pixels]).astype(np.float32)


def shape_vector(row):
    box_w, box_h = max(1.0, row["x2"] - row["x1"]), max(1.0, row["y2"] - row["y1"])
    return np.array([np.log(box_w / box_h), np.log(box_w * box_h / float(row["width"] * row["height"]))], dtype=np.float32)


def grey_patch(crop_bgr, contrast="equalise"):
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if contrast == "equalise":
        gray = cv2.equalizeHist(gray)
    elif contrast == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    elif contrast != "none":
        raise ValueError(f"unknown contrast {contrast!r}")
    return cv2.resize(gray, features.PATCH_SIZE, interpolation=cv2.INTER_AREA)


def describe(crop_bgr, row, groups=FEATURE_GROUPS, contrast="equalise"):
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown or not groups:
        raise ValueError(f"feature groups must come from {FEATURE_GROUPS}")
    parts = []
    if "colour" in groups:
        parts.append(colour_vector(crop_bgr))
    if "shape" in groups:
        parts.append(shape_vector(row))
    if "hog" in groups or "lbp" in groups:
        patch = grey_patch(crop_bgr, contrast)
        if "hog" in groups:
            parts.append(features.hog_vector(patch))
        if "lbp" in groups:
            parts.append(features.lbp_histogram(patch))
    return np.concatenate(parts)


def feature_matrix(crops, rows, groups=FEATURE_GROUPS, contrast="equalise"):
    return np.vstack([describe(crop, row, groups, contrast) for crop, (_, row) in zip(crops, rows.iterrows())])


def make_classifier(kind="svm_rbf", c=1.0, seed=SEED):
    c = 1.0 if c is None else c
    if kind == "svm_linear":
        return make_pipeline(StandardScaler(), LinearSVC(C=c, class_weight="balanced", max_iter=20000, random_state=seed))
    if kind == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed))
    if kind == "forest":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed)
    raise ValueError(f"unknown classifier {kind!r}")


def macro_f1(y_true, y_pred, labels=CLASSES):
    present = [c for c in labels if c in set(y_true)]
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def choose_c(kind, x_train, y_train, x_tune, y_tune, grid=(0.1, 1.0, 10.0)):
    scores = {}
    for c in grid:
        model = make_classifier(kind, c).fit(x_train, y_train)
        scores[c] = macro_f1(y_tune, model.predict(x_tune))
    best = max(scores, key=lambda c: (scores[c], -c))
    return best, scores


def choose_model(x_train, y_train, x_tune, y_tune, grid=(0.1, 1.0, 10.0)):
    scores = {}
    for c in grid:
        scores[("svm_rbf", c)] = macro_f1(y_tune, make_classifier("svm_rbf", c).fit(x_train, y_train).predict(x_tune))
    scores[("forest", None)] = macro_f1(y_tune, make_classifier("forest").fit(x_train, y_train).predict(x_tune))
    best = max(scores, key=lambda k: (scores[k], k[0] == "svm_rbf", -(k[1] or 0)))
    return best[0], best[1], {f"{k[0]} C={k[1]}" if k[1] is not None else k[0]: round(v, 4) for k, v in scores.items()}


def per_class(y_true, y_pred, labels=CLASSES):
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    return pd.DataFrame({"class": labels, "precision": precision.round(4), "recall": recall.round(4), "f1": f1.round(4), "plates": support})


def confusion(y_true, y_pred, labels=CLASSES):
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=list(labels)), index=list(labels), columns=list(labels))


def bootstrap_macro_f1(y_true, y_pred, groups, n=N_BOOTSTRAP, seed=SEED, level=0.95):
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        picked = np.concatenate([members[g] for g in rng.choice(unique, size=len(unique), replace=True)])
        scores.append(macro_f1(y_true[picked], y_pred[picked]))
    tail = (1 - level) / 2
    return float(np.quantile(scores, tail)), float(np.quantile(scores, 1 - tail))


def leave_out(y_true, y_pred, groups, label=SMALL_CLASS):
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    keep = y_true != label
    return y_true[keep], y_pred[keep], groups[keep]


def paired_change(y_true, pred_a, pred_b, groups, n=N_BOOTSTRAP, seed=SEED, level=0.95, without=None):
    y_true, pred_a, pred_b, groups = map(np.asarray, (y_true, pred_a, pred_b, groups))
    if without is not None:
        keep = y_true != without
        y_true, pred_a, pred_b, groups = y_true[keep], pred_a[keep], pred_b[keep], groups[keep]
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        picked = np.concatenate([members[g] for g in rng.choice(unique, size=len(unique), replace=True)])
        diffs.append(macro_f1(y_true[picked], pred_b[picked]) - macro_f1(y_true[picked], pred_a[picked]))
    tail = (1 - level) / 2
    low, high = float(np.quantile(diffs, tail)), float(np.quantile(diffs, 1 - tail))
    return {"change": round(macro_f1(y_true, pred_b) - macro_f1(y_true, pred_a), 4), "ci_low": round(low, 4), "ci_high": round(high, 4), "excludes_zero": bool(low > 0 or high < 0)}


def summary_row(name, y_true, y_pred, groups, seconds_per_plate, settings=""):
    low, high = bootstrap_macro_f1(y_true, y_pred, groups)
    kept = leave_out(y_true, y_pred, groups)
    low4, high4 = bootstrap_macro_f1(*kept)
    return {
        "method": name,
        "settings": settings,
        "plates": len(y_true),
        "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "macro_f1_ci_low": round(low, 4),
        "macro_f1_ci_high": round(high, 4),
        "macro_f1_4": round(macro_f1(kept[0], kept[1]), 4),
        "macro_f1_4_ci_low": round(low4, 4),
        "macro_f1_4_ci_high": round(high4, 4),
        "ms_per_plate": round(seconds_per_plate * 1000, 3),
    }


def timed_predict(model, crops, rows, groups, contrast="equalise"):
    started = time.perf_counter()
    x = feature_matrix(crops, rows, groups, contrast)
    predicted = model.predict(x)
    return predicted, (time.perf_counter() - started) / max(1, len(rows))


def failures(rows, y_true, y_pred):
    wrong = rows.assign(true=list(y_true), predicted=list(y_pred))
    return wrong[wrong["true"] != wrong["predicted"]].reset_index(drop=True)


def class_grid(crops, labels, per_class_count=8, seed=SEED, classes=CLASSES):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    rows = []
    for name in classes:
        index = np.flatnonzero(labels == name)
        if len(index) == 0:
            continue
        chosen = rng.choice(index, size=min(per_class_count, len(index)), replace=False)
        tiles = [crops[i] for i in chosen] + [np.zeros_like(crops[0])] * (per_class_count - len(chosen))
        rows.append(np.hstack([cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]))
    return np.vstack(rows)


def save_crops(path, crops, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, crops=crops, images=rows["image"].to_numpy())


def read_crops(path, rows):
    stored = np.load(path, allow_pickle=True)
    if list(stored["images"]) != list(rows["image"]):
        raise ValueError("saved crops do not match these plates, delete the file and run again")
    return stored["crops"]


def feature_blocks(crops, rows, contrast="equalise", groups=FEATURE_GROUPS):
    blocks = {}
    for group in groups:
        started = time.perf_counter()
        matrix = feature_matrix(crops, rows, (group,), contrast)
        blocks[group] = (matrix, (time.perf_counter() - started) / max(1, len(rows)))
    return blocks


def stack(blocks, groups):
    return np.hstack([blocks[g][0] for g in groups]), sum(blocks[g][1] for g in groups)


def hide_plate(crop_bgr, context):
    out = crop_bgr.copy()
    height, width = out.shape[:2]
    share = context / (1 + 2 * context)
    top, left = int(round(height * share)), int(round(width * share))
    out[top:height - top, left:width - left] = 127
    return out
