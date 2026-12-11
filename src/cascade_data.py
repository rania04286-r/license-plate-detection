import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import preprocess

SEED = 42
VIEWS = {
    "wide": {"w": 52, "h": 16, "min_aspect": 2.2, "max_aspect": 7.0},
    "square": {"w": 32, "h": 24, "min_aspect": 0.7, "max_aspect": 2.2},
}
MIN_CROP_FRACTION = 0.6
NEG_PATCH = (192, 128)
NEG_IMAGES = 2500
NEG_PER_IMAGE = 2
NEG_MARGIN = 8
NEG_NEAR_SPREAD = 260
MAX_POS = 1800
NUM_STAGES = 14


def view_of(box):
    width, height = box[2] - box[0], box[3] - box[1]
    if width <= 0 or height <= 0:
        return None
    aspect = width / height
    for name, spec in VIEWS.items():
        if spec["min_aspect"] <= aspect < spec["max_aspect"]:
            return name
    return None


def positive_crops(working, scale, boxes):
    found, skipped = [], {"no view": 0, "too small": 0}
    height, width = working.shape
    for box in boxes:
        name = view_of(box)
        if name is None:
            skipped["no view"] += 1
            continue
        spec = VIEWS[name]
        x1, y1, x2, y2 = [round(v * scale) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if (x2 - x1) < MIN_CROP_FRACTION * spec["w"] or (y2 - y1) < MIN_CROP_FRACTION * spec["h"]:
            skipped["too small"] += 1
            continue
        crop = working[y1:y2, x1:x2]
        found.append((name, cv2.resize(crop, (spec["w"], spec["h"]), interpolation=cv2.INTER_AREA)))
    return found, skipped


def _clear_of_plates(x, y, size, plates):
    pw, ph = size
    for a1, b1, a2, b2 in plates:
        if x < a2 + NEG_MARGIN and x + pw > a1 - NEG_MARGIN and y < b2 + NEG_MARGIN and y + ph > b1 - NEG_MARGIN:
            return False
    return True


def negative_patches(working, scale, boxes, rng, count=NEG_PER_IMAGE, size=NEG_PATCH):
    height, width = working.shape
    pw, ph = size
    if width < pw or height < ph:
        return []
    plates = [[v * scale for v in box] for box in boxes]
    patches = []
    for k in range(count):
        near = bool(plates) and k % 2 == 1
        for _ in range(60):
            if near:
                a1, b1, a2, b2 = plates[int(rng.integers(len(plates)))]
                cx = (a1 + a2) / 2 + rng.uniform(-NEG_NEAR_SPREAD, NEG_NEAR_SPREAD)
                cy = (b1 + b2) / 2 + rng.uniform(-NEG_NEAR_SPREAD, NEG_NEAR_SPREAD)
                x, y = int(cx - pw / 2), int(cy - ph / 2)
            else:
                x, y = int(rng.integers(0, width - pw + 1)), int(rng.integers(0, height - ph + 1))
            if x < 0 or y < 0 or x + pw > width or y + ph > height:
                continue
            if _clear_of_plates(x, y, size, plates):
                patches.append(working[y:y + ph, x:x + pw].copy())
                break
    return patches


def _process(task):
    index, path, boxes, want_negatives, seed = task
    image = cv2.imread(str(path))
    if image is None:
        return index, [], [], {"unreadable": 1}
    working, scale = preprocess.to_working(image)
    crops, skipped = positive_crops(working, scale, boxes)
    patches = []
    if want_negatives:
        patches = negative_patches(working, scale, boxes, np.random.default_rng([seed, index]))
    return index, crops, patches, skipped


def build(manifest, data_dir, out_dir, seed=SEED, workers=8):
    train = manifest[manifest["split"] == "train"].reset_index(drop=True)
    assert set(train["split"]) == {"train"}, "only training images may be used"
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    for name in VIEWS:
        (out_dir / f"pos_{name}").mkdir(parents=True, exist_ok=True)
    (out_dir / "neg").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    chosen = set(rng.permutation(len(train))[:NEG_IMAGES].tolist())
    tasks = [
        (i, Path(data_dir) / row.rel_path, json.loads(row.boxes), i in chosen, seed)
        for i, row in enumerate(train.itertuples())
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = sorted(pool.map(_process, tasks), key=lambda r: r[0])
    counts = {name: 0 for name in VIEWS}
    lists = {name: [] for name in VIEWS}
    skipped_total = {"no view": 0, "too small": 0, "unreadable": 0}
    negatives = []
    for index, crops, patches, skipped in results:
        for key, value in skipped.items():
            skipped_total[key] = skipped_total.get(key, 0) + value
        for name, crop in crops:
            counts[name] += 1
            relative = f"pos_{name}/{counts[name]:06d}.png"
            cv2.imwrite(str(out_dir / relative), crop)
            lists[name].append(f"{relative} 1 0 0 {VIEWS[name]['w']} {VIEWS[name]['h']}")
        for patch in patches:
            relative = f"neg/{len(negatives) + 1:06d}.png"
            cv2.imwrite(str(out_dir / relative), patch)
            negatives.append(relative)
    for name, lines in lists.items():
        (out_dir / f"pos_{name}.txt").write_text("".join(line + "\n" for line in lines))
    (out_dir / "neg.txt").write_text("".join(line + "\n" for line in negatives))
    config = {"seed": seed, "work_side": preprocess.WORK_SIDE, "stages": NUM_STAGES, "negatives": len(negatives), "views": {}}
    for name, spec in VIEWS.items():
        num_pos = min(MAX_POS, int(0.8 * counts[name]))
        config["views"][name] = {
            "w": spec["w"], "h": spec["h"], "positives": counts[name],
            "num_pos": num_pos, "num_neg": int(1.5 * num_pos),
        }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    summary = pd.DataFrame(
        [{"view": name, "window": f"{spec['w']} x {spec['h']}", "aspect from": spec["min_aspect"],
          "aspect to": spec["max_aspect"], "positive crops": counts[name],
          "used per stage": config["views"][name]["num_pos"]} for name, spec in VIEWS.items()]
    )
    return summary, skipped_total, config
