
import sys
import json
from pathlib import Path

import pandas as pd

# 1. Set project paths
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config
import detector
import robustness
import plate_evalscnd as ev


# 2. Load the team's baseline settings
base_settings = json.loads(
    (config.RESULTS / "baseline" / "settings.json").read_text()
)

models = {
    "wide": config.MODELS / "cascade_wide.xml",
    "square": config.MODELS / "cascade_square.xml"
}

# Folder for our Stage 4 results
output = config.RESULTS / "stage4" / "asmaa_robustness"
output.mkdir(parents=True, exist_ok=True)


# 3. Load validation hold-out images
manifest = ev.load_manifest(
    config.RESULTS / "manifest.csv"
)

val = ev.get_rows(manifest, "val")

hold = val[
    val["val_half"] == "hold"
].reset_index(drop=True)

assert len(hold) > 0
assert (hold["split"] == "val").all()

print("Hold-out images:", len(hold))


# 4. Load the baseline detector
model = detector.CascadeDetector(
    models,
    scale_factor=base_settings["scale_factor"],
    min_neighbors=base_settings["min_neighbors"]
)


# 5. Define robustness experiments
experiments = {
    "Original": model,

    "Dimmed": robustness.wrap_detector(
        model,
        lambda img: robustness.dim(img, factor=0.6)
    ),

    "Blurred": robustness.wrap_detector(
        model,
        lambda img: robustness.blur(img, size=5)
    )
}


# 6. Evaluate all conditions
results = []
evaluations = {}

for name, current_detector in experiments.items():

    # Clear detector cache before each experiment
    model.clear()

    res = ev.evaluate(
        current_detector,
        manifest,
        "val",
        config.DATA,
        rows=hold,
        name=name
    )

    # Apply the same score threshold
    res = ev.rescore(
        res,
        min_score=base_settings["score_threshold"]
    )

    evaluations[name] = res

    results.append({
        "Condition": name,
        "Images": res["n_images"],
        "Precision": res["precision"],
        "Recall": res["recall"],
        "F1": res["f1"],
        "TP": res["tp"],
        "FP": res["fp"],
        "FN": res["fn"],
        "Seconds_per_image": res["sec_per_image"]
    })

    print(name, ":", ev.summary(res, ci=False))


# 7. Save results
table = pd.DataFrame(results)

table.to_csv(
    output / "results.csv",
    index=False
)


# 8. Save experiment settings
settings = {
    "experiment": "Stage 4 robustness",
    "dataset": "validation hold-out only",
    "hold_images": len(hold),

    "conditions": {
        "Original": "No changes",
        "Dimmed": {"factor": 0.6},
        "Blurred": {"gaussian_kernel": 5}
    },

    "models": [str(p) for p in models.values()],

    "scale_factor": base_settings["scale_factor"],
    "min_neighbors": base_settings["min_neighbors"],
    "score_threshold": base_settings["score_threshold"],

    "nms_iou": ev.NMS_IOU,
    "matching_iou": ev.IOU_THRESHOLD
}

(output / "settings.json").write_text(
    json.dumps(settings, indent=2),
    encoding="utf-8"
)


# 9. Display final results
print("\nResults saved to:", output)
print(table.to_string(index=False))
