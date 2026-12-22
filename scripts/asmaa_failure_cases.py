
import sys
import json
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import detector
import robustness
import plate_evalscnd as ev


# 1. Load settings and models
settings = json.loads(
    (config.RESULTS / "baseline" / "settings.json").read_text()
)

models = {
    "wide": config.MODELS / "cascade_wide.xml",
    "square": config.MODELS / "cascade_square.xml"
}

output = config.RESULTS / "stage4" / "asmaa_robustness"
cases_dir = output / "failure_cases"
cases_dir.mkdir(parents=True, exist_ok=True)


# 2. Load validation hold-out
manifest = ev.load_manifest(config.RESULTS / "manifest.csv")
val = ev.get_rows(manifest, "val")
hold = val[val["val_half"] == "hold"].reset_index(drop=True)

assert len(hold) > 0
assert (hold["split"] == "val").all()

print("Hold-out images:", len(hold))


# 3. Create baseline detector
model = detector.CascadeDetector(
    models,
    scale_factor=settings["scale_factor"],
    min_neighbors=settings["min_neighbors"]
)

experiments = {
    "Original": model,
    "Dimmed": robustness.wrap_detector(
        model, lambda img: robustness.dim(img, factor=0.6)
    ),
    "Blurred": robustness.wrap_detector(
        model, lambda img: robustness.blur(img, size=5)
    )
}


# 4. Evaluate each condition
runs = {}

for name, current_detector in experiments.items():
    print("Evaluating:", name)
    model.clear()

    result = ev.evaluate(
        current_detector,
        manifest,
        "val",
        config.DATA,
        rows=hold,
        name=name
    )

    result = ev.rescore(
        result,
        min_score=settings["score_threshold"]
    )

    runs[name] = {
        row["image"]: row
        for row in result["per_image"]
    }

    print(name, ev.summary(result, ci=False))


# 5. Select five representative failure cases
original = runs["Original"]
dimmed = runs["Dimmed"]
blurred = runs["Blurred"]

selected = []
used = set()


def choose_case(label, condition):
    for image_id in original:
        if image_id in used:
            continue

        a = original[image_id]
        d = dimmed[image_id]
        b = blurred[image_id]

        if condition(a, d, b):
            selected.append((label, image_id))
            used.add(image_id)
            return True

    return False


choose_case(
    "Missed plate",
    lambda a, d, b: a["fn"] > 0
)

choose_case(
    "Poor localization",
    lambda a, d, b: "loc" in a["status"]
)

choose_case(
    "Background false positive",
    lambda a, d, b: "bg" in a["status"]
)

choose_case(
    "Blur recovered a plate",
    lambda a, d, b: b["fn"] < a["fn"]
)

choose_case(
    "Blur introduced a miss",
    lambda a, d, b: b["fn"] > a["fn"]
)

# Fill remaining slots with other actual errors
for image_id in original:
    if len(selected) == 5:
        break

    if image_id in used:
        continue

    a = original[image_id]
    d = dimmed[image_id]
    b = blurred[image_id]

    if any(
        row["fp"] > 0 or row["fn"] > 0
        for row in (a, d, b)
    ):
        selected.append(("Additional failure", image_id))
        used.add(image_id)


# 6. Draw ground truth and predicted boxes
def draw_result(row, condition):
    image = cv2.imread(row["path"])

    if image is None:
        raise FileNotFoundError(row["path"])

    if condition == "Dimmed":
        image = robustness.dim(image, factor=0.6)
    elif condition == "Blurred":
        image = robustness.blur(image, size=5)

    # Green = ground truth
    for gt in row["gts"]:
        x1, y1, x2, y2 = map(int, gt[:4])
        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

    # Red = predictions
    for pred, status in zip(
        row["preds"], row["status"]
    ):
        x1, y1, x2, y2 = map(int, pred[:4])

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 0, 255), 2
        )

        cv2.putText(
            image,
            status.upper(),
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

    title = (
        f"{condition} | "
        f"TP:{row['tp']} "
        f"FP:{row['fp']} "
        f"FN:{row['fn']}"
    )

    cv2.putText(
        image, title, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 0), 2
    )

    return image


# 7. Save comparison images and CSV
records = []

for number, (case_type, image_id) in enumerate(
    selected, start=1
):
    panels = []

    for condition in ("Original", "Dimmed", "Blurred"):
        row = runs[condition][image_id]
        panel = draw_result(row, condition)

        # Resize panels only for display
        height = 350
        width = max(
            1,
            round(panel.shape[1] * height / panel.shape[0])
        )

        panel = cv2.resize(panel, (width, height))
        panels.append(panel)

    comparison = cv2.hconcat(panels)
    filename = f"case_{number}.png"

    if not cv2.imwrite(
        str(cases_dir / filename), comparison
    ):
        raise RuntimeError(f"Could not save {filename}")

    a = original[image_id]
    d = dimmed[image_id]
    b = blurred[image_id]

    records.append({
        "Case": number,
        "Image": image_id,
        "Failure_Type": case_type,
        "Original_TP": a["tp"],
        "Original_FP": a["fp"],
        "Original_FN": a["fn"],
        "Dimmed_TP": d["tp"],
        "Dimmed_FP": d["fp"],
        "Dimmed_FN": d["fn"],
        "Blurred_TP": b["tp"],
        "Blurred_FP": b["fp"],
        "Blurred_FN": b["fn"],
        "Figure": filename
    })


table = pd.DataFrame(records)
table.to_csv(
    output / "failure_cases.csv",
    index=False
)

print("\nFailure cases saved to:", cases_dir)
print(table.to_string(index=False))
