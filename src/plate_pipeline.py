
import json
import time

import cv2
import numpy as np
import pandas as pd

import plate_evalscnd as ev
import plate_type as pt

NO_PLATE = "no plate found"
IOU_LOCATED = 0.5


def top_box(detections, width, height):
    kept = ev.nms(ev.clean_dets(detections, width, height))
    if not kept:
        return None

    best = max(kept, key=lambda d: d[4])
    return [float(v) for v in best[:5]]


def best_overlap(box, references):
    if box is None or not references:
        return 0.0

    return max(ev.iou(box[:4], r) for r in references)


def box_row(box, image):
    height, width = image.shape[:2]

    return {
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
        "width": width,
        "height": height
    }


def classify_box(
    image,
    box,
    model,
    groups=pt.FEATURE_GROUPS,
    contrast="equalise"
):
    row = box_row(box, image)
    crop = pt.crop_plate(image, box[:4])

    return model.predict(
        pt.describe(crop, row, groups, contrast)[None, :]
    )[0]


def run_one(
    image,
    references,
    detector,
    model,
    groups=pt.FEATURE_GROUPS,
    contrast="equalise"
):
    return run_one_models(
        image,
        references,
        detector,
        {"model": model},
        groups,
        contrast
    )["model"]


def run_one_models(
    image,
    references,
    detector,
    models,
    groups=pt.FEATURE_GROUPS,
    contrast="equalise"
):
    """
    Find the plate once, then classify its type
    using each classifier in models.
    """

    started = time.perf_counter()

    height, width = image.shape[:2]

    box = top_box(
        detector(image),
        width,
        height
    )

    find_seconds = time.perf_counter() - started

    overlap = round(
        best_overlap(box, references),
        4
    )

    out = {}

    for name, model in models.items():

        started = time.perf_counter()

        predicted = (
            NO_PLATE
            if box is None
            else classify_box(
                image,
                box,
                model,
                groups,
                contrast
            )
        )

        out[name] = {
            "box": box,
            "predicted": predicted,
            "iou": overlap,
            "seconds": (
                find_seconds
                + time.perf_counter()
                - started
            )
        }

    return out


def run_pipeline_models(
    rows,
    manifest,
    data_dir,
    detector,
    models,
    groups=pt.FEATURE_GROUPS,
    contrast="equalise",
    transform=None,
    allow_test=False
):
    """
    Run the full plate detection and classification pipeline.

    Optional transform:
        None      -> original image
        callable  -> transform image before detection

    Examples:
        robustness.blur(image, size=5)
        robustness.dim(image, factor=0.6)
    """

    by_image = manifest.set_index("image")

    tables = {
        name: []
        for name in models
    }

    for _, row in rows.iterrows():

        # Never evaluate on the locked test set
        if row["split"] == "test" and not allow_test:
            raise PermissionError(
                "The test set is locked until "
                "the final evaluation (Stage 5)."
            )

        entry = by_image.loc[row["image"]]

        # 1. Read original image
        image = pt.read_image(
            by_image,
            row["image"],
            data_dir
        )

        # 2. Apply optional robustness transformation
        # BEFORE detection and classification
        if transform is not None:
            image = transform(image.copy())

        # 3. Load the original ground-truth boxes
        references = json.loads(entry["boxes"])

        # 4. Run the full system
        results = run_one_models(
            image,
            references,
            detector,
            models,
            groups,
            contrast
        )

        # 5. Store the results for each classifier
        for name, result in results.items():

            tables[name].append(
                {
                    "image": row["image"],
                    "group": row["group"],
                    "true": row["label"],
                    "predicted": result["predicted"],
                    "found": result["box"] is not None,
                    "located": result["iou"] >= IOU_LOCATED,
                    "iou": result["iou"],
                    "box": (
                        None
                        if result["box"] is None
                        else [
                            round(v, 1)
                            for v in result["box"][:4]
                        ]
                    ),
                    "ms": round(
                        result["seconds"] * 1000,
                        2
                    ),
                }
            )

    return {
        name: pd.DataFrame(table)
        for name, table in tables.items()
    }


def run_pipeline(
    rows,
    manifest,
    data_dir,
    detector,
    model,
    groups=pt.FEATURE_GROUPS,
    contrast="equalise",
    transform=None,
    allow_test=False
):
    """
    Run the full pipeline with one classifier.
    """

    return run_pipeline_models(
        rows,
        manifest,
        data_dir,
        detector,
        {"model": model},
        groups=groups,
        contrast=contrast,
        transform=transform,
        allow_test=allow_test
    )["model"]


def summarise(name, table):

    truth = table["true"].to_numpy()
    predicted = table["predicted"].to_numpy()
    groups = table["group"].to_numpy()

    row = pt.summary_row(
        name,
        truth,
        predicted,
        groups,
        table["ms"].mean() / 1000
    )

    row.pop("ms_per_plate")

    located = table[table["located"]]

    misplaced = table[
        table["found"] & ~table["located"]
    ]

    row.update(
        {
            "ms_per_image": round(
                table["ms"].mean(),
                2
            ),

            "share_with_a_box": round(
                float(table["found"].mean()),
                4
            ),

            "share_located": round(
                float(table["located"].mean()),
                4
            ),

            "accuracy_when_located": (
                round(
                    float(
                        (
                            located["true"]
                            == located["predicted"]
                        ).mean()
                    ),
                    4
                )
                if len(located)
                else None
            ),

            "accuracy_when_misplaced": (
                round(
                    float(
                        (
                            misplaced["true"]
                            == misplaced["predicted"]
                        ).mean()
                    ),
                    4
                )
                if len(misplaced)
                else None
            ),
        }
    )

    return row


def confusion_with_missing(
    table,
    classes=pt.CLASSES
):
    columns = list(classes) + [NO_PLATE]

    return pd.crosstab(
        pd.Categorical(
            table["true"],
            categories=list(classes)
        ),
        pd.Categorical(
            table["predicted"],
            categories=columns
        ),
        dropna=False
    )


def draw_result(image, row, references):

    shown = image.copy()

    thick = max(
        2,
        image.shape[1] // 250
    )

    # Ground truth boxes: white
    for r in references:
        cv2.rectangle(
            shown,
            (int(r[0]), int(r[1])),
            (int(r[2]), int(r[3])),
            (255, 255, 255),
            thick
        )

    # Predicted box: green if correctly located, red otherwise
    if row["box"] is not None:

        colour = (
            (0, 200, 0)
            if row["located"]
            else (0, 0, 255)
        )

        x1, y1, x2, y2 = [
            int(v)
            for v in row["box"]
        ]

        cv2.rectangle(
            shown,
            (x1, y1),
            (x2, y2),
            colour,
            thick
        )

    return cv2.cvtColor(
        shown,
        cv2.COLOR_BGR2RGB
    )
