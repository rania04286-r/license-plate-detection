import json
import platform
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

__version__ = "2.1"

IOU_THRESHOLD = 0.5
NMS_IOU = 0.3
LOC_IOU_MIN = 0.1
MIN_SIDE = 1
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
BOOTSTRAP_SEED = 42
SIZE_BINS = 3
DPI = 200

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
MIN_FAMILY_IMAGES = 30
_KEEP = object()


def read_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        boxes.append([int(float(b.find(t).text)) for t in ("xmin", "ymin", "xmax", "ymax")])
    return w, h, boxes


def load_manifest(path, verbose=True):
    m = pd.read_csv(path)
    missing = {"split", "image"} - set(m.columns)
    if missing:
        raise ValueError(f"manifest is missing column(s): {sorted(missing)}")
    if verbose:
        print("images per split:", m["split"].value_counts().to_dict())
    return m


def get_rows(manifest, split, n=None, seed=0, allow_test=False):
    if split == "test" and not allow_test:
        raise PermissionError("The test set is locked until the final evaluation (Stage 5). Use 'train' or 'val'.")
    rows = manifest[manifest["split"] == split]
    if len(rows) == 0:
        raise ValueError(f"no images with split == {split!r} in the manifest")
    if n is not None and n < len(rows):
        rows = rows.sample(n=n, random_state=seed)
    return rows.reset_index(drop=True)


def image_path(data_dir, row):
    if "rel_path" in row and isinstance(row["rel_path"], str):
        return Path(data_dir) / row["rel_path"]
    return Path(data_dir) / row["roboflow_split"] / row["image"]


def load_example(data_dir, row, cache=None):
    p = image_path(data_dir, row)
    if cache is not None and p in cache:
        return cache[p]
    img = cv2.imread(str(p))
    if img is None:
        raise FileNotFoundError(p)
    if "boxes" in row and isinstance(row["boxes"], str):
        boxes = json.loads(row["boxes"])
    else:
        _, _, boxes = read_voc(p.with_suffix(".xml"))
    if cache is not None:
        cache[p] = (img, boxes)
    return img, boxes


def clean_dets(dets, w, h):
    out = []
    for d in (dets if dets is not None else []):
        d = [float(v) for v in d]
        if len(d) == 4:
            d.append(1.0)
        x1, y1, x2, y2, s = d[:5]
        if not np.isfinite([x1, y1, x2, y2, s]).all():
            continue
        x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
        y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            continue
        out.append([x1, y1, x2, y2, s])
    return out


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(dets, thr=NMS_IOU):
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(iou(d[:4], k[:4]) <= thr for k in keep):
            keep.append(d)
    return keep


def match_detail(preds, gts, thr=IOU_THRESHOLD, loc_min=LOC_IOU_MIN):
    order = sorted(range(len(preds)), key=lambda i: -preds[i][4] if len(preds[i]) > 4 else 0)
    used = set()
    status = [None] * len(preds)
    matched = [None] * len(preds)
    match_iou = [None] * len(preds)
    for i in order:
        best, best_j, best_any = 0.0, None, 0.0
        for j, g in enumerate(gts):
            v = iou(preds[i][:4], g)
            best_any = max(best_any, v)
            if j not in used and v > best:
                best, best_j = v, j
        if best_j is not None and best >= thr:
            used.add(best_j)
            status[i], matched[i], match_iou[i] = "tp", best_j, best
        elif best_any >= thr:
            status[i] = "dup"
        elif best_any >= loc_min:
            status[i] = "loc"
        else:
            status[i] = "bg"
    return dict(status=status, matched=matched, match_iou=match_iou)


def match_boxes(preds, gts, thr=IOU_THRESHOLD):
    st = match_detail(preds, gts, thr)["status"]
    tp = st.count("tp")
    return tp, len(preds) - tp, len(gts) - tp


def _operating_point(dets, det, n_gt, min_score):
    keep = [k for k, d in enumerate(dets) if min_score is None or d[4] >= min_score]
    status = [det["status"][k] for k in keep]
    tp = status.count("tp")
    hit = [False] * n_gt
    for k in keep:
        if det["matched"][k] is not None:
            hit[det["matched"][k]] = True
    return dict(preds=[dets[k] for k in keep], status=status, tp=tp, fp=len(keep) - tp, fn=n_gt - tp,
                gt_hit=hit, fp_types={t: status.count(t) for t in ("dup", "loc", "bg")},
                tp_ious=[det["match_iou"][k] for k in keep if det["match_iou"][k] is not None])


def _score(items, split, thr, nms_thr, min_score, seed, name):
    per_image = []
    TP = FP = FN = 0
    types = dict(dup=0, loc=0, bg=0)
    tp_ious = []
    for it in items:
        dets = nms(it["raw"], nms_thr) if nms_thr is not None else sorted(it["raw"], key=lambda d: -d[4])
        det = match_detail(dets, it["gts"], thr)
        op = _operating_point(dets, det, len(it["gts"]), min_score)
        r = dict(it)
        r.update(dets_all=dets, status_all=det["status"], preds=op["preds"], status=op["status"],
                 tp=op["tp"], fp=op["fp"], fn=op["fn"], gt_hit=op["gt_hit"], fp_types=op["fp_types"])
        per_image.append(r)
        TP, FP, FN = TP + op["tp"], FP + op["fp"], FN + op["fn"]
        for t in types:
            types[t] += op["fp_types"][t]
        tp_ious += op["tp_ious"]
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    secs = np.array([it["sec"] for it in items])
    res = dict(name=name, split=split, n_images=len(items), iou_threshold=thr, nms_iou=nms_thr,
               min_score=min_score, tp=TP, fp=FP, fn=FN, fp_types=types,
               precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4),
               sec_per_image=round(float(secs.mean()), 4), sec_median=round(float(np.median(secs)), 4),
               seed=seed, tp_ious=tp_ious, per_image=per_image)
    res["ap"] = pr_curve(res)["ap"]
    return res


def evaluate(detector, manifest, split, data_dir, n=None, seed=0, thr=IOU_THRESHOLD, allow_test=False,
             cache=None, nms_thr=NMS_IOU, min_score=None, name=None, rows=None):
    if rows is None:
        rows = get_rows(manifest, split, n=n, seed=seed, allow_test=allow_test)
    elif not allow_test and (rows["split"] == "test").any():
        raise PermissionError("The test set is locked until the final evaluation (Stage 5).")
    items = []
    for _, row in rows.iterrows():
        img, gts = load_example(data_dir, row, cache=cache)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        raw = detector(img.copy())
        cleaned = clean_dets(raw, w, h)
        if nms_thr is not None:
            nms(cleaned, nms_thr)
        sec = time.perf_counter() - t0
        items.append(dict(image=row["image"], path=str(image_path(data_dir, row)), gts=gts, wh=(w, h),
                          raw=cleaned, sec=sec))
    return _score(items, split, thr, nms_thr, min_score, seed, name or "method")


def rescore(res, nms_thr=_KEEP, min_score=_KEEP, thr=_KEEP):
    items = [{k: r[k] for k in ("image", "path", "gts", "wh", "raw", "sec")} for r in res["per_image"]]
    return _score(items, res["split"],
                  res["iou_threshold"] if thr is _KEEP else thr,
                  res["nms_iou"] if nms_thr is _KEEP else nms_thr,
                  res["min_score"] if min_score is _KEEP else min_score,
                  res["seed"], res["name"])


def pr_curve(res):
    imgs = res["per_image"]
    n_gt = sum(len(r["gts"]) for r in imgs)
    scores = np.array([d[4] for r in imgs for d in r["dets_all"]], float)
    is_tp = np.array([s == "tp" for r in imgs for s in r["status_all"]], bool)
    empty = dict(threshold=np.array([]), precision=np.array([]), recall=np.array([]), f1=np.array([]),
                 ap=None, has_scores=False)
    if len(scores) == 0 or n_gt == 0:
        return empty
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], is_tp[order]
    ctp, cfp = np.cumsum(t), np.cumsum(~t)
    last = np.r_[s[1:] != s[:-1], True]
    thr_, tp_, fp_ = s[last], ctp[last], cfp[last]
    prec = tp_ / (tp_ + fp_)
    rec = tp_ / n_gt
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    has_scores = len(thr_) > 1
    ap = None
    if has_scores:
        envelope = np.maximum.accumulate(prec[::-1])[::-1]
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * envelope))
    return dict(threshold=thr_, precision=prec, recall=rec, f1=f1, ap=ap, has_scores=has_scores)


def best_threshold(res):
    c = pr_curve(res)
    if not c["has_scores"]:
        return None
    i = int(np.argmax(c["f1"]))
    return dict(min_score=float(c["threshold"][i]), precision=float(c["precision"][i]),
                recall=float(c["recall"][i]), f1=float(c["f1"][i]))


def _prf(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def _counts(res):
    imgs = res["per_image"]
    return tuple(np.array([r[k] for r in imgs], float) for k in ("tp", "fp", "fn"))


def _resample_sums(tp, fp, fn, keys, n_boot, seed):
    rng = np.random.default_rng(seed)
    if keys is None:
        n = len(tp)
        idx = rng.integers(0, n, size=(n_boot, n))
        return tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)
    codes = pd.factorize(pd.Series(list(keys)))[0]
    k = int(codes.max()) + 1
    g_tp, g_fp, g_fn = (np.bincount(codes, weights=x, minlength=k) for x in (tp, fp, fn))
    idx = rng.integers(0, k, size=(n_boot, k))
    return g_tp[idx].sum(1), g_fp[idx].sum(1), g_fn[idx].sum(1)


def _keys(res, groups):
    return None if groups is None else [groups[r["image"]] for r in res["per_image"]]


def group_map(manifest):
    return dict(zip(manifest["image"], manifest["group"]))


def bootstrap_ci(res, n_boot=N_BOOTSTRAP, level=CI_LEVEL, seed=BOOTSTRAP_SEED, groups=None):
    tp, fp, fn = _counts(res)
    p, r, f = _prf(*_resample_sums(tp, fp, fn, _keys(res, groups), n_boot, seed))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
            for k, v in (("precision", p), ("recall", r), ("f1", f))}


def compare(res_a, res_b, n_boot=N_BOOTSTRAP, level=CI_LEVEL, seed=BOOTSTRAP_SEED, groups=None):
    if [r["image"] for r in res_a["per_image"]] != [r["image"] for r in res_b["per_image"]]:
        raise ValueError("compare() needs both runs on exactly the same images (same split, n and seed).")
    keys = _keys(res_a, groups)
    fa = _prf(*_resample_sums(*_counts(res_a), keys, n_boot, seed))[2]
    fb = _prf(*_resample_sums(*_counts(res_b), keys, n_boot, seed))[2]
    d = fa - fb
    lo, hi = np.percentile(d, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return dict(f1_a=res_a["f1"], f1_b=res_b["f1"], diff=round(res_a["f1"] - res_b["f1"], 4),
                ci=(float(lo), float(hi)), significant=bool(lo > 0 or hi < 0))


def compare_table(results, baseline=None, groups=None, target_gain=None, n_boot=N_BOOTSTRAP):
    results = _as_dict(results)
    base_name = baseline or next(iter(results))
    base = results[base_name]
    pct = int(CI_LEVEL * 100)
    rows = []
    for name, res in results.items():
        lo, hi = bootstrap_ci(res, n_boot=n_boot, groups=groups)["f1"]
        row = {"Method": name, "Precision": res["precision"], "Recall": res["recall"], "F1": res["f1"],
               f"F1 {pct}% CI": f"{lo:.3f} to {hi:.3f}"}
        if name == base_name:
            row.update({f"Diff vs {base_name}": "baseline", f"Diff {pct}% CI": "", "Verdict": ""})
            if target_gain is not None:
                row[f"Gain >= {target_gain:.2f}"] = ""
        else:
            c = compare(res, base, n_boot=n_boot, groups=groups)
            d_lo, d_hi = c["ci"]
            row.update({f"Diff vs {base_name}": f"{c['diff']:+.4f}", f"Diff {pct}% CI": f"{d_lo:+.3f} to {d_hi:+.3f}",
                        "Verdict": "better" if d_lo > 0 else "worse" if d_hi < 0 else "not clear"})
            if target_gain is not None:
                row[f"Gain >= {target_gain:.2f}"] = "yes" if (c["diff"] >= target_gain and d_lo > 0) else "no"
        row.update({"FN": res["fn"], "FP": res["fp"], "ms/image": round(res["sec_per_image"] * 1000, 1)})
        rows.append(row)
    return pd.DataFrame(rows)


def recall_by_size(results, n_bins=SIZE_BINS):
    results = _as_dict(results)
    first = next(iter(results.values()))
    area = lambda g, wh: (g[2] - g[0]) * (g[3] - g[1]) / float(wh[0] * wh[1])
    all_areas = [area(g, r["wh"]) for r in first["per_image"] for g in r["gts"]]
    edges = np.quantile(all_areas, np.linspace(0, 1, n_bins + 1))
    out = dict(edges=edges, n=[0] * n_bins, recall={})
    for name, res in results.items():
        hits, tot = np.zeros(n_bins), np.zeros(n_bins)
        for r in res["per_image"]:
            for g, hit in zip(r["gts"], r["gt_hit"]):
                b = int(np.clip(np.digitize(area(g, r["wh"]), edges[1:-1]), 0, n_bins - 1))
                tot[b] += 1
                hits[b] += hit
        out["recall"][name] = np.divide(hits, tot, out=np.zeros(n_bins), where=tot > 0)
        out["n"] = tot.astype(int).tolist()
    return out


_FAMILY_RULES = [
    ("CarLongPlateGen", r"CarLongPlateGen\d+", re.I),
    ("CarLongPlate", r"CarLongPlate\d+", re.I),
    ("xemayBigPlate", r"xemayBigPlate\d+", re.I),
    ("xemay", r"xemay\d+", re.I),
    ("quandoi/ngoaigiao (augmented)", r"(?:boder|border|brightness|rotate|crop)?(?:quandoi|ngoaigiao)\d+$", re.I),
    ("pic_", r"pic_\d+", re.I),
    ("Cars", r"Cars\d+_png", re.I),
    ("IMG_conv", r"IMG_\d+-conv_jpeg", re.I),
    ("hex-named", r"[0-9a-f]{16}$", 0),
]
_FAMILY_COMPILED = [(fam, re.compile(pat, flags)) for fam, pat, flags in _FAMILY_RULES]
_ROBOFLOW_TAIL = re.compile(r"[._-]?(?:jpg|jpeg|png)\.rf\.[0-9a-f]{32}\.(?:jpg|jpeg|png)$", re.I)


def family_of(image_name):
    stem = _ROBOFLOW_TAIL.sub("", image_name)
    for fam, pat in _FAMILY_COMPILED:
        if pat.match(stem):
            return fam
    return "other"


def by_family(results, min_images=MIN_FAMILY_IMAGES, groups=None, ci=True):
    results = _as_dict(results)
    first = next(iter(results.values()))
    fam = np.array([family_of(r["image"]) for r in first["per_image"]])
    names, counts = np.unique(fam, return_counts=True)
    small = set(names[counts < min_images])
    fam = np.array(["other (small families)" if f in small else f for f in fam])
    order = sorted(set(fam), key=lambda f: (f.startswith("other"), -int((fam == f).sum())))
    rows = []
    for name, res in results.items():
        tp, fp, fn = _counts(res)
        keys = None if groups is None else np.array(_keys(res, groups), dtype=object)
        for f in order:
            m = fam == f
            t, p_, n_ = tp[m].sum(), fp[m].sum(), fn[m].sum()
            prec = t / (t + p_) if t + p_ else 0.0
            rec = t / (t + n_) if t + n_ else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            row = {"Method": name, "Family": f, "Images": int(m.sum()), "Plates": int(t + n_), "TP": int(t),
                   "FP": int(p_), "FN": int(n_), "Precision": round(prec, 4), "Recall": round(rec, 4),
                   "F1": round(f1, 4)}
            if ci:
                s = _resample_sums(tp[m], fp[m], fn[m], None if keys is None else keys[m], N_BOOTSTRAP, BOOTSTRAP_SEED)
                lo, hi = np.percentile(_prf(*s)[2], [(1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100])
                row.update({"F1 low": round(float(lo), 3), "F1 high": round(float(hi), 3)})
            rows.append(row)
    return pd.DataFrame(rows)


def summary(res, ci=True):
    line = (f"{res['split']}: {res['n_images']} images | precision {res['precision']:.3f} | recall {res['recall']:.3f} | "
            f"F1 {res['f1']:.3f} | TP {res['tp']} FP {res['fp']} FN {res['fn']} | {res['sec_per_image'] * 1000:.0f} ms/image")
    if res.get("ap") is not None:
        line += f" | AP {res['ap']:.3f}"
    if ci:
        lo, hi = bootstrap_ci(res)["f1"]
        line += f" | F1 {int(CI_LEVEL * 100)}% CI [{lo:.3f}, {hi:.3f}]"
    return line


def error_types(res):
    imgs = res["per_image"]
    ft = res["fp_types"]
    return {
        "images with a missed plate": sum(1 for r in imgs if r["fn"] > 0),
        "images with a wrong box": sum(1 for r in imgs if r["fp"] > 0),
        "images with both": sum(1 for r in imgs if r["fn"] > 0 and r["fp"] > 0),
        "perfect images": sum(1 for r in imgs if r["fn"] == 0 and r["fp"] == 0),
        "total wrong boxes (FP)": res["fp"],
        "  of which duplicates": ft["dup"],
        "  of which poorly placed (IoU 0.1 to 0.5)": ft["loc"],
        "  of which on background": ft["bg"],
        "total missed plates (FN)": res["fn"],
    }


def results_table(results, ci=True):
    rows = []
    for name, res in _as_dict(results).items():
        row = {"Method": name, "Precision": res["precision"], "Recall": res["recall"], "F1": res["f1"]}
        if ci:
            lo, hi = bootstrap_ci(res)["f1"]
            row[f"F1 {int(CI_LEVEL * 100)}% CI"] = f"{lo:.3f} to {hi:.3f}"
        row.update({"AP": None if res["ap"] is None else round(res["ap"], 3),
                    "ms/image": round(res["sec_per_image"] * 1000, 1),
                    "FN": res["fn"], "FP": res["fp"], "FP duplicates": res["fp_types"]["dup"],
                    "FP poorly placed": res["fp_types"]["loc"], "FP background": res["fp_types"]["bg"]})
        rows.append(row)
    return pd.DataFrame(rows)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_results(res, out_path, settings=None, method=None):
    skip = {"per_image", "tp_ious"}
    rec = {k: v for k, v in res.items() if k not in skip}
    rec.update(method=method or res.get("name"), settings=settings or {},
               ci={k: list(v) for k, v in bootstrap_ci(res).items()},
               device=platform.platform(), processor=platform.processor() or platform.machine(),
               python=sys.version.split()[0], opencv=cv2.__version__, numpy=np.__version__,
               date=time.strftime("%Y-%m-%d %H:%M"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(rec, indent=2, default=_jsonable))
    return rec


def draw(img_bgr, gts=(), preds=(), thick=3):
    out = img_bgr.copy()
    for g in gts:
        cv2.rectangle(out, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 200, 0), thick)
    for p in preds:
        cv2.rectangle(out, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 0, 255), max(1, thick - 1))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


_RC = {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
       "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True, "figure.dpi": 100}


def _as_dict(results):
    if "per_image" in results:
        return {results.get("name") or "method": results}
    return results


def _finish(fig, save, show):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=DPI, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def gallery(res, kind="miss", k=6, seed=0, save=None, show=True):
    import matplotlib.pyplot as plt
    pick = {"miss": lambda r: r["fn"] > 0, "wrong": lambda r: r["fp"] > 0,
            "dup": lambda r: r["fp_types"]["dup"] > 0,
            "good": lambda r: r["fn"] == 0 and r["fp"] == 0}[kind]
    rows = [r for r in res["per_image"] if pick(r)]
    if not rows:
        print(f"No examples of kind '{kind}'.")
        return
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))[:k]]
    cols = min(3, len(rows))
    nrows = (len(rows) + cols - 1) // cols
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(nrows, cols, figsize=(5 * cols, 3.6 * nrows))
        axes = np.atleast_1d(axes).ravel()
        for ax, r in zip(axes, rows):
            img = cv2.imread(r["path"])
            ax.imshow(draw(img, r["gts"], r["preds"]))
            ax.set_title(f"{r['image'][:28]}  TP{r['tp']} FP{r['fp']} FN{r['fn']}", fontsize=9)
            ax.axis("off")
        for ax in axes[len(rows):]:
            ax.axis("off")
        fig.suptitle(f"{res['name']}: {kind} examples (green = real plate, red = detection)", fontsize=10)
        _finish(fig, save, show)


def plot_pr(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(6, 5))
        for lvl in (0.2, 0.4, 0.6, 0.8):
            r = np.linspace(lvl / 2 + 0.001, 1, 200)
            p = lvl * r / (2 * r - lvl)
            ok = (p >= 0) & (p <= 1.0)
            ax.plot(r[ok], p[ok], color="grey", ls=":", lw=1)
            ax.text(0.99, lvl * 1 / (2 - lvl) + 0.01, f"F1={lvl:.1f}", color="grey", fontsize=8, ha="right")
        for i, (name, res) in enumerate(results.items()):
            c = PALETTE[i % len(PALETTE)]
            cur = pr_curve(res)
            if cur["has_scores"]:
                ax.plot(cur["recall"], cur["precision"], color=c, lw=2,
                        label=f"{name} (AP {cur['ap']:.2f})")
            else:
                ax.plot([], [], color=c, label=f"{name} (no scores, one point)")
            ax.scatter([res["recall"]], [res["precision"]], color=c, s=60, zorder=5, edgecolor="white")
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
               title=f"Precision-recall (IoU >= {IOU_THRESHOLD})")
        ax.legend(loc="lower left", fontsize=9)
        _finish(fig, save, show)


def plot_error_breakdown(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    names = list(results)[::-1]
    with plt.rc_context(_RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 0.9 * len(names) + 2.6), sharey=True)
        left = [("found", "#009E73"), ("missed (FN)", "#D55E00")]
        right = [("correct (TP)", "#009E73"), ("duplicate", "#E69F00"),
                 ("poorly placed", "#56B4E9"), ("on background", "#D55E00")]
        for y, name in enumerate(names):
            r = results[name]
            n_gt = max(1, r["tp"] + r["fn"])
            n_det = max(1, r["tp"] + r["fp"])
            vals_l = [r["tp"] / n_gt, r["fn"] / n_gt]
            ft = r["fp_types"]
            vals_r = [r["tp"] / n_det, ft["dup"] / n_det, ft["loc"] / n_det, ft["bg"] / n_det]
            for ax, vals, spec in ((a, vals_l, left), (b, vals_r, right)):
                x0 = 0
                for v, (lab, col) in zip(vals, spec):
                    ax.barh(y, v * 100, left=x0, color=col, height=0.6, label=lab if y == 0 else None)
                    if v > 0.07:
                        ax.text(x0 + v * 50, y, f"{v * 100:.0f}%", ha="center", va="center", color="white", fontsize=9)
                    x0 += v * 100
        a.set_yticks(range(len(names)), names)
        a.set(xlim=(0, 100), xlabel="% of real plates", title="Real plates")
        b.set(xlim=(0, 100), xlabel="% of detections", title="Detections")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9, frameon=False)
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9, frameon=False)
        for ax in (a, b):
            ax.grid(False)
        _finish(fig, save, show)


def plot_metrics(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    keys = ["precision", "recall", "f1"]
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(results) + 2), 4.5))
        w = 0.8 / len(keys)
        for j, k in enumerate(keys):
            vals = [res[k] for res in results.values()]
            cis = [bootstrap_ci(res)[k] for res in results.values()]
            err = [[v - lo for v, (lo, _) in zip(vals, cis)], [hi - v for v, (_, hi) in zip(vals, cis)]]
            x = np.arange(len(results)) + (j - 1) * w
            ax.bar(x, vals, w, yerr=err, capsize=3, color=PALETTE[j], label=k.upper() if k == "f1" else k.capitalize())
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(results)), list(results))
        ax.set(ylim=(0, 1.1), ylabel="score",
               title=f"Precision / recall / F1 with {int(CI_LEVEL * 100)}% bootstrap interval")
        ax.legend(ncol=3, loc="upper center", fontsize=9)
        _finish(fig, save, show)


def plot_by_size(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    info = recall_by_size(results)
    e = info["edges"] * 100
    labels = [f"small\n{e[0]:.2f}-{e[1]:.2f}%\n(n={info['n'][0]})",
              f"medium\n{e[1]:.2f}-{e[2]:.2f}%\n(n={info['n'][1]})",
              f"large\n{e[2]:.2f}-{e[3]:.2f}%\n(n={info['n'][2]})"]
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        w = 0.8 / len(results)
        for i, (name, rec) in enumerate(info["recall"].items()):
            x = np.arange(SIZE_BINS) + (i - (len(results) - 1) / 2) * w
            ax.bar(x, rec, w, color=PALETTE[i % len(PALETTE)], label=name)
            for xi, v in zip(x, rec):
                ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(SIZE_BINS), labels)
        ax.set(ylim=(0, 1.1), ylabel="recall", xlabel="plate area as % of the image",
               title="Recall by plate size")
        ax.legend(fontsize=9)
        _finish(fig, save, show)


def plot_by_family(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    tab = by_family(results)
    fams = list(dict.fromkeys(tab["Family"]))
    n_img = tab[tab["Method"] == next(iter(results))].set_index("Family")["Images"].reindex(fams)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(max(7, 1.45 * len(fams) + 2), 4.8))
        w = 0.8 / len(results)
        for i, name in enumerate(results):
            t = tab[tab["Method"] == name].set_index("Family").reindex(fams)
            x = np.arange(len(fams)) + (i - (len(results) - 1) / 2) * w
            err = [(t["F1"] - t["F1 low"]).clip(lower=0), (t["F1 high"] - t["F1"]).clip(lower=0)]
            ax.bar(x, t["F1"], w, yerr=err, capsize=2, color=PALETTE[i % len(PALETTE)], label=name)
            for xi, v, top in zip(x, t["F1"], t["F1 high"]):
                ax.text(xi, top + 0.015, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(fams)), [f"{f}\n(n={n})" for f, n in zip(fams, n_img)], fontsize=8)
        ax.set(ylim=(0, 1.15), ylabel="F1", title="F1 by file family")
        ax.legend(fontsize=9)
        _finish(fig, save, show)


def plot_iou_hist(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bins = np.linspace(IOU_THRESHOLD, 1.0, 11)
        for i, (name, res) in enumerate(results.items()):
            v = np.array(res["tp_ious"])
            if len(v) == 0:
                continue
            ax.hist(v, bins=bins, histtype="step", lw=2, color=PALETTE[i % len(PALETTE)],
                    label=f"{name} (median {np.median(v):.2f})")
        ax.set(xlabel="IoU of correct detections", ylabel="number of detections",
               title="Box quality of the correct detections")
        ax.legend(fontsize=9)
        _finish(fig, save, show)


def plot_speed_f1(results, save=None, show=True):
    import matplotlib.pyplot as plt
    results = _as_dict(results)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ms = [max(r["sec_per_image"] * 1000, 0.01) for r in results.values()]
        for i, (name, res) in enumerate(results.items()):
            lo, hi = bootstrap_ci(res)["f1"]
            x = max(res["sec_per_image"] * 1000, 0.01)
            ax.errorbar(x, res["f1"], yerr=[[res["f1"] - lo], [hi - res["f1"]]], fmt="o", ms=9, capsize=3,
                        color=PALETTE[i % len(PALETTE)])
            ax.annotate(name, (x, res["f1"]), textcoords="offset points", xytext=(8, 6), fontsize=9)
        if max(ms) / min(ms) > 20:
            ax.set_xscale("log")
        ax.set(xlabel="milliseconds per image", ylabel="F1", ylim=(0, 1.05), title="Accuracy vs speed")
        _finish(fig, save, show)


def plot_sweeps(res, nms_grid=None, save=None, show=True):
    import matplotlib.pyplot as plt
    nms_grid = list(np.round(np.arange(0.1, 1.01, 0.1), 2)) if nms_grid is None else list(nms_grid)
    with plt.rc_context(_RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
        cur = pr_curve(res)
        if cur["has_scores"]:
            for k, col, lab in (("precision", PALETTE[0], "precision"), ("recall", PALETTE[1], "recall"),
                                ("f1", PALETTE[2], "F1")):
                a.plot(cur["threshold"], cur[k], color=col, lw=2, label=lab)
            i = int(np.argmax(cur["f1"]))
            a.axvline(cur["threshold"][i], color="grey", ls="--")
            a.set_title(f"Score cut-off (best F1 {cur['f1'][i]:.2f} at {cur['threshold'][i]:.2f})")
            a.legend(fontsize=9)
        else:
            a.text(0.5, 0.5, "This detector gives no real scores\n(all boxes have the same score)",
                   ha="center", va="center", transform=a.transAxes)
            a.set_title("Score cut-off")
        a.set(xlabel="keep boxes with score >=", ylabel="value", ylim=(0, 1.05))
        f1s, precs = [], []
        for t in nms_grid:
            r = rescore(res, nms_thr=t)
            f1s.append(r["f1"])
            precs.append(r["precision"])
        b.plot(nms_grid, f1s, "o-", color=PALETTE[2], lw=2, label="F1")
        b.plot(nms_grid, precs, "s--", color=PALETTE[0], lw=1.5, label="precision")
        b.axvline(NMS_IOU, color="grey", ls="--")
        b.text(NMS_IOU + 0.01, 0.02, f"team setting {NMS_IOU}", color="grey", fontsize=8)
        b.set(xlabel="NMS IoU threshold (1.0 = no NMS)", ylabel="value", ylim=(0, 1.05),
              title="Effect of the NMS threshold")
        b.legend(fontsize=9)
        fig.suptitle(res["name"], fontsize=11)
        _finish(fig, save, show)


def plot_protocol(save=None, show=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    steps = [
        ("1  Image", "one image from the\nmanifest split\n(test is locked)", PALETTE[5]),
        ("2  Your detector", "returns candidate boxes\n[x1, y1, x2, y2, score]", PALETTE[5]),
        ("3  Clean", f"swap inverted corners,\nclip to the image,\ndrop boxes < {MIN_SIDE} px", PALETTE[4]),
        ("4  NMS (duplicates)", f"box overlapping a better\nbox by IoU > {NMS_IOU}\nis removed", PALETTE[4]),
        ("5  Match", f"best score first,\nIoU >= {IOU_THRESHOLD} with a plate,\neach plate used once", PALETTE[2]),
        ("6  Label every box", f"TP / duplicate / poorly placed\n(IoU {LOC_IOU_MIN} to {IOU_THRESHOLD}) / background\nunmatched plates = FN", PALETTE[2]),
        ("7  Score", f"precision, recall, F1, AP\n{int(CI_LEVEL * 100)}% bootstrap interval\n({N_BOOTSTRAP} resamples)", PALETTE[0]),
    ]
    bw, bh, gap = 2.7, 1.55, 0.55
    pos = [(i * (bw + gap), 2.6) for i in range(4)] + [((3 - j) * (bw + gap), 0.5) for j in range(3)]
    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(13, 4.8))
        for (x, y), (title, body, col) in zip(pos, steps):
            ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.12",
                                        fc=col, ec="none", alpha=0.18))
            ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.12",
                                        fc="none", ec=col, lw=1.8))
            ax.text(x + bw / 2, y + bh - 0.28, title, ha="center", va="center", fontweight="bold", fontsize=11)
            ax.text(x + bw / 2, y + 0.58, body, ha="center", va="center", fontsize=9.5, linespacing=1.4)
        arrow = dict(arrowstyle="-|>", lw=1.6, color="#444444")
        for i in range(3):
            ax.annotate("", xy=(pos[i + 1][0] - 0.03, 3.375), xytext=(pos[i][0] + bw + 0.03, 3.375), arrowprops=arrow)
        ax.annotate("", xy=(pos[4][0] + bw / 2, pos[4][1] + bh + 0.03),
                    xytext=(pos[3][0] + bw / 2, pos[3][1] - 0.03), arrowprops=arrow)
        for i in (4, 5):
            ax.annotate("", xy=(pos[i + 1][0] + bw + 0.03, 1.275), xytext=(pos[i][0] - 0.03, 1.275), arrowprops=arrow)
        ax.set(xlim=(-0.2, 4 * bw + 3 * gap + 0.2), ylim=(0.2, 4.4))
        ax.axis("off")
        ax.set_title("What plate_eval.evaluate() does to every method", fontsize=13, pad=4)
        _finish(fig, save, show)


def make_report(results, out_dir="report", n_gallery=6):
    results = _as_dict(results)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(show=False)
    plot_protocol(save=out / "00_protocol.png", **kw)
    plot_metrics(results, save=out / "01_metrics_ci.png", **kw)
    plot_pr(results, save=out / "02_pr_curves.png", **kw)
    plot_error_breakdown(results, save=out / "03_error_breakdown.png", **kw)
    plot_by_size(results, save=out / "04_recall_by_size.png", **kw)
    plot_by_family(results, save=out / "04b_f1_by_family.png", **kw)
    plot_iou_hist(results, save=out / "05_iou_of_correct_boxes.png", **kw)
    plot_speed_f1(results, save=out / "06_speed_vs_f1.png", **kw)
    for name, res in results.items():
        tag = "".join(c if c.isalnum() else "_" for c in name)
        plot_sweeps(res, save=out / f"07_sweeps_{tag}.png", **kw)
        for kind in ("miss", "wrong", "dup"):
            gallery(res, kind=kind, k=n_gallery, save=out / f"08_gallery_{kind}_{tag}.png", show=False)
        save_results(res, out / f"result_{tag}.json", method=name)
    by_family(results).to_csv(out / "by_family.csv", index=False)
    if len(results) > 1:
        compare_table(results).to_csv(out / "compare_table.csv", index=False)
    table = results_table(results)
    table.to_csv(out / "results_table.csv", index=False)
    try:
        (out / "results_table.md").write_text(table.to_markdown(index=False))
    except ImportError:
        pass
    print(f"report written to {out.resolve()}")
    return table
