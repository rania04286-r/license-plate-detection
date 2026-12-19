import numpy as np
import pandas as pd

import features
import plate_evalscnd as ev
import preprocess
import recheck

SEEDS = (42, 43, 44)
TRAIN_N = 1000
REFERENCE = "full"

VARIANTS = {
    "full": {"spec": features.FeatureSpec(), "refine": True},
    "no HOG": {"spec": features.FeatureSpec(use_hog=False), "refine": True},
    "no LBP": {"spec": features.FeatureSpec(use_lbp=False), "refine": True},
    "no shape": {"spec": features.FeatureSpec(use_shape=False), "refine": True},
    "no refinement": {"spec": features.FeatureSpec(), "refine": False},
}


def make_model(name):
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}, choose one of {list(VARIANTS)}")
    setting = VARIANTS[name]
    return recheck.BoxRecheck(setting["spec"], refine=setting["refine"])


def describe_variants():
    rows = []
    for name, setting in VARIANTS.items():
        spec = setting["spec"]
        rows.append(
            {
                "variant": name,
                "HOG": spec.use_hog,
                "LBP": spec.use_lbp,
                "shape": spec.use_shape,
                "refinement": setting["refine"],
                "numbers per box": features.feature_length(spec),
            }
        )
    return pd.DataFrame(rows)


def prepare_training(cascade, rows, data_dir):
    prepared = []
    for _, row in rows.iterrows():
        image, boxes = ev.load_example(data_dir, row)
        working, scale = preprocess.to_working(image, cascade.work_side)
        candidates = cascade.on_working(working)
        references = [[v * scale for v in box] for box in boxes]
        prepared.append((working, candidates, references))
    return prepared


def training_set(prepared, spec):
    parts = [recheck.build_examples(working, candidates, references, spec) for working, candidates, references in prepared]
    return [np.concatenate([part[i] for part in parts]) for i in range(4)]


def run_variant(name, prepared, cascade, manifest, data_dir, tune, hold):
    model = make_model(name)
    model.fit(*training_set(prepared, model.spec))
    pipeline = recheck.RecheckDetector(cascade, model)
    res_tune = ev.evaluate(pipeline, manifest, "val", data_dir, rows=tune, name=name)
    best = ev.best_threshold(res_tune)
    threshold = None if best is None else best["min_score"]
    res_raw = ev.evaluate(pipeline, manifest, "val", data_dir, rows=hold, name=name)
    return ev.rescore(res_raw, min_score=threshold), threshold


def record(name, seed, res, threshold, cascade_ms):
    recheck_ms = res["sec_per_image"] * 1000
    return {
        "variant": name,
        "seed": seed,
        "threshold": None if threshold is None else round(threshold, 4),
        "precision": res["precision"],
        "recall": res["recall"],
        "f1": res["f1"],
        "ap": res["ap"],
        "tp": res["tp"],
        "fp": res["fp"],
        "fn": res["fn"],
        "recheck_ms": round(recheck_ms, 1),
        "pipeline_ms": round(cascade_ms + recheck_ms, 1),
    }


def summarise(table):
    out = table.groupby("variant", sort=False).agg(
        runs=("f1", "size"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        f1_min=("f1", "min"),
        f1_max=("f1", "max"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        ap=("ap", "mean"),
        pipeline_ms=("pipeline_ms", "mean"),
    ).reset_index()
    full = out.loc[out["variant"] == REFERENCE, "f1_mean"].iloc[0]
    out["f1_change_vs_full"] = out["f1_mean"] - full
    return out.round(4)


def paired_table(results, groups):
    rows = []
    for (name, seed), res in results.items():
        if name == REFERENCE:
            continue
        diff = ev.compare(res, results[(REFERENCE, seed)], groups=groups)
        rows.append(
            {
                "variant": name,
                "seed": seed,
                "f1_change_vs_full": diff["diff"],
                "ci_low": round(diff["ci"][0], 4),
                "ci_high": round(diff["ci"][1], 4),
                "interval_excludes_zero": diff["significant"],
            }
        )
    return pd.DataFrame(rows)


def gain_table(results, base, groups):
    rows = []
    for (name, seed), res in results.items():
        if name != REFERENCE:
            continue
        diff = ev.compare(res, base, groups=groups)
        rows.append(
            {
                "seed": seed,
                "f1_full": res["f1"],
                "f1_baseline": base["f1"],
                "gain": diff["diff"],
                "ci_low": round(diff["ci"][0], 4),
                "ci_high": round(diff["ci"][1], 4),
            }
        )
    return pd.DataFrame(rows)


def plot_f1(table, baseline_f1, save=None):
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(table["variant"]))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, name in enumerate(names):
        values = table.loc[table["variant"] == name, "f1"].to_numpy()
        ax.bar(i, values.mean(), color="#9ecae1", width=0.6)
        ax.scatter([i] * len(values), values, color="black", s=18, zorder=3)
    ax.axhline(baseline_f1, color="#D55E00", linestyle="--", linewidth=1)
    ax.text(len(names) - 0.5, baseline_f1 + 0.005, "baseline", color="#D55E00", ha="right", fontsize=9)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("F1 on the hold-out images")
    ax.set_ylim(min(baseline_f1, table["f1"].min()) - 0.05, table["f1"].max() + 0.04)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150)
    return fig
