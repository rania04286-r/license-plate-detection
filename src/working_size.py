import json

import cv2
import numpy as np
import pandas as pd

import cascade_data
import detector
import plate_evalscnd as ev
import preprocess_options as po

SIDES = (640, 800, 1024)
CONTRASTS = ("equalise", "clahe")
BASELINE = (640, "equalise")
CANDIDATE_NEIGHBORS = 1
COLOURS = {"equalise": "#0072B2", "clahe": "#D55E00"}


class OptionsDetector(detector.CascadeDetector):
    def __init__(self, model_paths, scale_factor=1.1, min_neighbors=3, work_side=po.WORK_SIDE, contrast="equalise"):
        po.check_contrast(contrast)
        super().__init__(model_paths, scale_factor, min_neighbors, po.check_side(work_side))
        self.contrast = contrast

    def raw(self, image_bgr):
        working, scale = po.to_working_with(image_bgr, self.work_side, self.contrast)
        found = self.working_candidates(image_bgr, working)
        return [[d[0] / scale, d[1] / scale, d[2] / scale, d[3] / scale, d[4], d[5]] for d in found]


def variant_name(side, contrast):
    return f"{side} {contrast}"


def variants(sides=SIDES, contrasts=CONTRASTS):
    return [(side, contrast) for contrast in contrasts for side in sides]


def run_variant(models, side, contrast, scale_factor, min_neighbors, manifest, data_dir, tune, hold):
    name = variant_name(side, contrast)
    finder = OptionsDetector(models, scale_factor, min_neighbors, side, contrast)
    best = ev.best_threshold(ev.evaluate(finder, manifest, "val", data_dir, rows=tune, name=name))
    threshold = None if best is None else best["min_score"]
    finder.clear()
    res_raw = ev.evaluate(finder, manifest, "val", data_dir, rows=hold, name=name)
    return ev.rescore(res_raw, min_score=threshold), threshold


def run_candidates(models, side, contrast, scale_factor, manifest, data_dir, hold):
    finder = OptionsDetector(models, scale_factor, CANDIDATE_NEIGHBORS, side, contrast)
    return ev.evaluate(finder, manifest, "val", data_dir, rows=hold, name=f"{variant_name(side, contrast)} candidates")


def record(side, contrast, res, threshold, candidates, groups=None):
    low, high = ev.bootstrap_ci(res, groups=groups)["f1"]
    return {
        "variant": variant_name(side, contrast),
        "work_side": side,
        "contrast": contrast,
        "threshold": None if threshold is None else round(threshold, 4),
        "precision": res["precision"],
        "recall": res["recall"],
        "f1": res["f1"],
        "f1_ci_low": round(low, 4),
        "f1_ci_high": round(high, 4),
        "ap": None if res["ap"] is None else round(res["ap"], 4),
        "tp": res["tp"],
        "fp": res["fp"],
        "fn": res["fn"],
        "ms_per_image": round(res["sec_per_image"] * 1000, 1),
        "candidate_recall": candidates["recall"],
    }


def change_vs_baseline(results, groups=None, baseline=BASELINE):
    rows = []
    for key, res in results.items():
        if key == baseline:
            continue
        diff = ev.compare(res, results[baseline], groups=groups)
        rows.append(
            {
                "variant": variant_name(*key),
                "f1_change_vs_baseline": diff["diff"],
                "change_ci_low": round(diff["ci"][0], 4),
                "change_ci_high": round(diff["ci"][1], 4),
                "interval_excludes_zero": diff["significant"],
            }
        )
    return pd.DataFrame(rows)


def results_table(records, changes):
    table = pd.DataFrame(records).merge(changes, on="variant", how="left")
    base = table["variant"] == variant_name(*BASELINE)
    table.loc[base, "f1_change_vs_baseline"] = 0.0
    return table


def plate_sizes(rows):
    out = []
    for _, row in rows.iterrows():
        for box in json.loads(row["boxes"]):
            out.append((cascade_data.view_of(box), box[2] - box[0], box[3] - box[1], max(row["width"], row["height"])))
    return out


def below_window(rows, sides=SIDES):
    sizes = plate_sizes(rows)
    table = []
    for side in sides:
        small = 0
        shaped = 0
        for view, width, height, longest in sizes:
            if view is None:
                continue
            shaped += 1
            spec = cascade_data.VIEWS[view]
            scale = side / longest
            small += width * scale < spec["w"] or height * scale < spec["h"]
        table.append(
            {
                "work_side": side,
                "plates": len(sizes),
                "plates_with_a_window_shape": shaped,
                "smaller_than_window": small,
                "smaller_pct": round(100 * small / shaped, 1) if shaped else 0.0,
            }
        )
    return pd.DataFrame(table)


def newly_found(res_a, res_b):
    picks = []
    for a, b in zip(res_a["per_image"], res_b["per_image"]):
        if a["image"] != b["image"]:
            raise ValueError("both runs must use the same images in the same order")
        if any(hit_b and not hit_a for hit_a, hit_b in zip(a["gt_hit"], b["gt_hit"])):
            picks.append((a, b))
    return picks


def plot_summary(table, save=None):
    import matplotlib.pyplot as plt

    panels = (("f1", "F1 on the hold-out half"), ("candidate_recall", "candidate recall (minNeighbors 1)"), ("ms_per_image", "ms per image"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (column, title) in zip(axes, panels):
        for shift, (contrast, part) in zip((-8, 8), table.groupby("contrast", sort=False)):
            part = part.sort_values("work_side")
            colour = COLOURS.get(contrast, "black")
            ax.plot(part["work_side"], part[column], marker="o", color=colour, label=contrast)
            if column == "f1":
                spread = [part["f1"] - part["f1_ci_low"], part["f1_ci_high"] - part["f1"]]
                ax.errorbar(part["work_side"] + shift, part["f1"], yerr=spread, fmt="none", ecolor=colour, alpha=0.5, capsize=3)
        ax.set_title(title)
        ax.set_xlabel("working size (longer side, px)")
        ax.set_xticks(sorted(table["work_side"].unique()))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150)
    return fig


def plot_newly_found(pairs, names, k=4, seed=42, save=None):
    import matplotlib.pyplot as plt

    if not pairs:
        return None
    rng = np.random.default_rng(seed)
    chosen = [pairs[i] for i in sorted(rng.permutation(len(pairs))[:k])]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(10, 3.2 * len(chosen)), squeeze=False)
    for row, pair in zip(axes, chosen):
        image = cv2.imread(pair[0]["path"])
        for ax, item, name in zip(row, pair, names):
            ax.imshow(ev.draw(image, item["gts"], item["preds"]))
            ax.set_title(f"{name}: found {sum(item['gt_hit'])} of {len(item['gts'])}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150)
    return fig
