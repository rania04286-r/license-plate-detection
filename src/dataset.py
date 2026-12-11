import hashlib
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
BOX_KEYS = ("xmin", "ymin", "xmax", "ymax")


def list_samples(root):
    rows = []
    for split in SPLITS:
        for path in sorted((Path(root) / split).iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                rows.append(
                    {
                        "image": path.name,
                        "rel_path": f"{split}/{path.name}",
                        "xml": path.with_suffix(".xml").name,
                        "roboflow_split": split,
                    }
                )
    return pd.DataFrame(rows)


def read_annotation(xml_path):
    try:
        root = ET.parse(xml_path).getroot()
        width = int(root.findtext("size/width"))
        height = int(root.findtext("size/height"))
        objects = root.findall("object")
        names = [obj.findtext("name") for obj in objects]
        boxes = [[int(float(obj.findtext(f"bndbox/{key}"))) for key in BOX_KEYS] for obj in objects]
    except (ET.ParseError, TypeError, ValueError, FileNotFoundError):
        return None
    return {"width": width, "height": height, "names": names, "boxes": boxes}


CLIP_TOLERANCE = 2


def box_status(box, width, height, tolerance=CLIP_TOLERANCE):
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return "unusable"
    overshoot = max(-x1, -y1, x2 - width, y2 - height)
    if overshoot <= 0:
        return "valid"
    return "clip" if overshoot <= tolerance else "unusable"


def clip_box(box, width, height):
    x1, y1, x2, y2 = box
    return [max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)]


def clean_boxes(boxes_json, width, height):
    boxes = json.loads(boxes_json)
    return json.dumps([clip_box(box, width, height) for box in boxes])


def inspect_sample(root, row):
    path = Path(root) / row["rel_path"]
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    readable = image is not None and image.size > 0
    height, width = image.shape[:2] if readable else (0, 0)
    annotation = read_annotation(path.with_suffix(".xml"))
    record = {
        "image": row["image"],
        "md5": hashlib.md5(data).hexdigest(),
        "file_bytes": len(data),
        "readable": readable,
        "width": width,
        "height": height,
        "xml_ok": annotation is not None,
        "xml_width": 0,
        "xml_height": 0,
        "size_match": False,
        "n_boxes": 0,
        "n_invalid_boxes": 0,
        "n_clip": 0,
        "n_unusable": 0,
        "class_names": "",
        "boxes": "[]",
    }
    if annotation is not None:
        statuses = [box_status(box, annotation["width"], annotation["height"]) for box in annotation["boxes"]]
        record.update(
            xml_width=annotation["width"],
            xml_height=annotation["height"],
            size_match=readable and (width, height) == (annotation["width"], annotation["height"]),
            n_boxes=len(annotation["boxes"]),
            n_invalid_boxes=len(statuses) - statuses.count("valid"),
            n_clip=statuses.count("clip"),
            n_unusable=statuses.count("unusable"),
            class_names="|".join(sorted(set(annotation["names"]))),
            boxes=json.dumps(annotation["boxes"]),
        )
    return record


def inspect_all(root, samples, workers=8):
    rows = [row for _, row in samples.iterrows()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda row: inspect_sample(root, row), rows))
    return pd.concat([samples.reset_index(drop=True), pd.DataFrame(records).drop(columns="image")], axis=1)


def plate_area_fractions(audit):
    fractions = []
    for _, row in audit[audit.readable & audit.xml_ok].iterrows():
        for x1, y1, x2, y2 in json.loads(row["boxes"]):
            fractions.append((x2 - x1) * (y2 - y1) / (row["width"] * row["height"]))
    return np.array(fractions)


def load_image(path):
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_boxes(image, boxes, colour=(0, 200, 0), thickness=3):
    canvas = image.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)
    return canvas
