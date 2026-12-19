
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import detector
import recheck
import plate_evalscnd as ev

OUT = REPO / "results/stage4/alma_thresholds"
DATA = REPO / "data/raw"


def main():

    settings = json.loads(
        (OUT / "settings.json").read_text()
    )

    manifest = ev.load_manifest(
        REPO / "results/manifest.csv"
    )

    val = ev.get_rows(manifest, "val")

    hold = val[
        val["val_half"] == "hold"
    ].reset_index(drop=True)

    assert set(hold["split"]) == {"val"}
    assert set(hold["val_half"]) == {"hold"}
    assert len(hold) == 774
    assert hold["n_boxes"].sum() == 815

    print("Hold-out images:", len(hold))

    models = {
        "wide": REPO / "models/cascade_wide.xml",
        "square": REPO / "models/cascade_square.xml"
    }

    cascade = detector.CascadeDetector(
        models,
        scale_factor=settings["scale_factor"],
        min_neighbors=settings["candidate_min_neighbors"],
        work_side=settings["work_side"]
    )

    model = joblib.load(
        REPO / "models/recheck_v2.joblib"
    )

    pipeline = recheck.RecheckDetector(
        cascade, model
    )

    raw = ev.evaluate(
        pipeline,
        manifest,
        "val",
        DATA,
        rows=hold,
        seed=42,
        thr=0.5,
        nms_thr=None,
        name="Alma Stage 4"
    )

    groups = ev.group_map(hold)

    reference = ev.rescore(
        raw,
        nms_thr=settings["reference"]["nms_iou"],
        min_score=settings["reference"]["score_threshold"]
    )

    records = []

    for nms_iou in settings["nms_iou_grid"]:

        for threshold in settings["score_threshold_grid"]:

            result = ev.rescore(
                raw,
                nms_thr=nms_iou,
                min_score=threshold
            )

            ci = ev.bootstrap_ci(
                result,
                groups=groups,
                n_boot=1000,
                seed=42
            )

            change = ev.compare(
                result,
                reference,
                groups=groups,
                n_boot=1000,
                seed=42
            )

            records.append({
                "nms_iou": nms_iou,
                "score_threshold": threshold,
                "images": len(hold),
                "tp": result["tp"],
                "fp": result["fp"],
                "fn": result["fn"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
                "ap": result["ap"],
                "f1_ci_low": ci["f1"][0],
                "f1_ci_high": ci["f1"][1],
                "f1_change_vs_reference": change["diff"],
                "change_ci_low": change["ci"][0],
                "change_ci_high": change["ci"][1]
            })

            print(
                f"NMS={nms_iou}, "
                f"Score={threshold:.4f}, "
                f"F1={result['f1']:.4f}"
            )

    table = pd.DataFrame(records)

    table.to_csv(
        OUT / "results_table.csv",
        index=False
    )

    print("\nTotal experiments:", len(table))
    print("\nHighest observed F1:")
    print(table.loc[table["f1"].idxmax()])
    print("\nResults saved successfully")


if __name__ == "__main__":
    main()
