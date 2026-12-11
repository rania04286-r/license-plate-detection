import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

HASH_SIZE = 8
MAX_BITS = 8
SEED = 42
ROBOFLOW_TAIL = re.compile(r"[._-]?(?:jpg|jpeg|png)\.rf\.[0-9a-f]{32}\.(?:jpg|jpeg|png)$", re.I)
AUGMENTED_NAME = re.compile(r"^(?:boder|border|brightness|rotate|crop)?(quandoi|ngoaigiao)(\d+)$", re.I)


def fingerprint_bits(image):
    small = image.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(small)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten().astype(np.float32)


def fingerprint_pair(path):
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    return fingerprint_bits(image), fingerprint_bits(ImageOps.mirror(image))


def fingerprint_all(root, rel_paths, workers=8):
    paths = [Path(root) / rel for rel in rel_paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(tqdm(pool.map(fingerprint_pair, paths), total=len(paths)))
    return np.array([r[0] for r in results]), np.array([r[1] for r in results])


def cached_fingerprints(root, images, rel_paths, cache_file):
    cache_file = Path(cache_file)
    if cache_file.exists():
        stored = np.load(cache_file, allow_pickle=True)
        if list(stored["images"]) == list(images):
            return stored["plain"], stored["mirrored"]
    plain, mirrored = fingerprint_all(root, rel_paths)
    np.savez_compressed(cache_file, images=np.array(list(images), dtype=object), plain=plain, mirrored=mirrored)
    return plain, mirrored


def differing_bits(first, second):
    return first @ (1 - second).T + (1 - first) @ second.T


def find_pairs(plain, mirrored, max_bits=MAX_BITS, chunk=1000):
    parts = []
    for start in range(0, len(plain), chunk):
        block = plain[start:start + chunk]
        straight = differing_bits(block, plain)
        flipped = differing_bits(block, mirrored)
        local, cols = np.where(np.minimum(straight, flipped) <= max_bits)
        rows = local + start
        keep = rows != cols
        local, rows, cols = local[keep], rows[keep], cols[keep]
        parts.append(
            pd.DataFrame(
                {
                    "i": rows,
                    "j": cols,
                    "straight": np.rint(straight[local, cols]).astype(np.int16),
                    "flipped": np.rint(flipped[local, cols]).astype(np.int16),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def group_by_fingerprint(count, pairs, limit):
    close = np.minimum(pairs["straight"], pairs["flipped"]).to_numpy() <= limit
    graph = coo_matrix(
        (np.ones(close.sum()), (pairs["i"].to_numpy()[close], pairs["j"].to_numpy()[close])),
        shape=(count, count),
    )
    return connected_components(graph, directed=False)


def choose_limit(count, pairs, start=MAX_BITS):
    biggest_allowed = max(100, count // 100)
    history = []
    for limit in range(start, -1, -1):
        n_groups, labels = group_by_fingerprint(count, pairs, limit)
        largest = int(np.bincount(labels).max())
        history.append({"max_bits": limit, "groups": n_groups, "largest_group": largest})
        if largest <= biggest_allowed:
            break
    return limit, labels, pd.DataFrame(history)


def name_key(image):
    match = AUGMENTED_NAME.match(ROBOFLOW_TAIL.sub("", image))
    return f"{match.group(1).lower()}{int(match.group(2))}" if match else None


def merge_by_name(images, fingerprint_labels):
    count = len(images)
    position = pd.Series(np.arange(count))
    keys = pd.Series([name_key(name) for name in images], dtype=object)
    first_in_group = position.groupby(fingerprint_labels).transform("min").to_numpy()
    first_with_key = position.groupby(keys).transform("min").fillna(position).astype(int).to_numpy()
    graph = coo_matrix(
        (np.ones(2 * count), (np.r_[position, position], np.r_[first_in_group, first_with_key])),
        shape=(count, count),
    )
    n_groups, labels = connected_components(graph, directed=False)
    return n_groups, labels, keys


def pick_examples(pairs, limit, per_kind=2, seed=SEED):
    rng = np.random.default_rng(seed)
    once = pairs[pairs["i"] < pairs["j"]]
    kinds = {
        "same fingerprint": once[once["straight"] == 0],
        "near copy": once[(once["straight"] > 0) & (once["straight"] <= limit)],
        "mirror copy": once[(once["straight"] > limit) & (once["flipped"] <= limit)],
    }
    chosen = []
    for kind, found in kinds.items():
        if len(found):
            for take in rng.choice(len(found), min(per_kind, len(found)), replace=False):
                row = found.iloc[take]
                chosen.append((kind, int(row["i"]), int(row["j"])))
    return chosen


def roboflow_overlap(frame):
    counts = frame.groupby(["group", "roboflow_split"]).size().unstack(fill_value=0)
    for name in ("train", "valid", "test"):
        if name not in counts:
            counts[name] = 0
    return counts


def test_images_with_twin(frame):
    counts = roboflow_overlap(frame)
    elsewhere = (counts["train"] + counts["valid"]).reindex(frame["group"]).to_numpy() > 0
    return int(((frame["roboflow_split"] == "test").to_numpy() & elsewhere).sum())


def split_by_group(group, seed=SEED, test_size=0.15):
    frame = pd.DataFrame({"group": np.asarray(group)})
    first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rest_index, test_index = next(first.split(frame, groups=frame["group"]))
    rest = frame.iloc[rest_index]
    second = GroupShuffleSplit(n_splits=1, test_size=test_size / (1 - test_size), random_state=seed)
    train_index, val_index = next(second.split(rest, groups=rest["group"]))
    labels = pd.Series("test", index=frame.index)
    labels.loc[rest.index[train_index]] = "train"
    labels.loc[rest.index[val_index]] = "val"
    return labels.to_numpy()


def validation_halves(frame, seed=SEED):
    halves = pd.Series("", index=frame.index)
    val = frame[frame["split"] == "val"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    tune_index, hold_index = next(splitter.split(val, groups=val["group"]))
    halves.loc[val.index[tune_index]] = "tune"
    halves.loc[val.index[hold_index]] = "hold"
    return halves.to_numpy()
