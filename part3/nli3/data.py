"""Step 0 data rebuild for Project 3.

Takes the objects the P2 notebook already rebuilds (clean training pool, 40k working
set, CV folds for seeds 0/3/5, cleaned dev and test) and adds what P3 needs:

* wid            a stable id per working-set item (its index in working_set)
* fold_of        {cv_seed: array}: the validation fold of every wid. One inference pass
                 over the working set then gives all 15 fold accuracies, paired
                 fold-for-fold with the P1/P2 vectors.
* demo_pool      training-pool items whose (premise, hypothesis) is NOT in the working
                 set. Few-shot demos come only from here.
* screen         a stratified sample of dev, disjoint from P2's 1,500-item error-analysis
                 sample, for prompt screening (Step 2).
* fingerprints   sha256 of every split, so a rebuild on another machine can be checked.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .prompts import unpack


def item_key(item) -> tuple[str, str, int]:
    return unpack(item)


def pair_key(item) -> tuple[str, str]:
    p, h, _ = unpack(item)
    return p, h


def fingerprint(items) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(item_key(it), ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def label_counts(items) -> dict:
    return dict(sorted(Counter(unpack(i)[2] for i in items).items()))


def check_items(items, name: str) -> None:
    """Fail loudly if a split is not ((premise, hypothesis), label) with labels 0/1/2."""
    for it in items[:1000]:
        try:
            p, h, l = unpack(it)
        except Exception as e:
            raise TypeError(f"{name}: item {it!r} is not ((premise, hypothesis), label)") from e
        if not (isinstance(p, str) and isinstance(h, str)) or l not in (0, 1, 2):
            raise TypeError(f"{name}: bad item {it!r}")


def assign_folds(working_set, cv_sets: dict) -> dict:
    """{cv_seed: int array of len(working_set)}: validation fold of each wid.

    Matching is by (premise, hypothesis, label) as a multiset, so duplicated pairs and
    folds that hold copies rather than the original objects are both handled.
    """
    slots = defaultdict(list)
    for wid, it in enumerate(working_set):
        slots[item_key(it)].append(wid)
    fold_of = {}
    for seed, folds in cv_sets.items():
        free = {k: list(v) for k, v in slots.items()}
        f = np.full(len(working_set), -1, dtype=int)
        for fold, split in folds.items():
            for it in split["validation"]:
                f[free[item_key(it)].pop()] = int(fold)
            n_train, n_val = len(split["training"]), len(split["validation"])
            if n_train + n_val != len(working_set):
                raise ValueError(f"seed {seed} fold {fold}: {n_train}+{n_val} != {len(working_set)}")
        if (f < 0).any():
            raise ValueError(f"seed {seed}: {int((f < 0).sum())} items in no validation fold")
        fold_of[int(seed)] = f
    return fold_of


def build_demo_pool(train_pool, working_set) -> list:
    ws_keys = {pair_key(it) for it in working_set}
    return [it for it in train_pool if pair_key(it) not in ws_keys]


def load_p2_error_keys(csv_path) -> set:
    """(premise, hypothesis) keys of P2's Step 8 dev sample (error_analysis.csv)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    return set(zip(df["premise"], df["hypothesis"]))


def stratified_sample(items, n: int, seed: int, exclude: set | None = None):
    """n items stratified by label (proportional allocation). Returns (items, indices)."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, it in enumerate(items):
        if exclude and pair_key(it) in exclude:
            continue
        by_label[unpack(it)[2]].append(i)
    total = sum(len(v) for v in by_label.values())
    if n > total:
        raise ValueError(f"asked for {n} items but only {total} are available after exclusions")
    alloc = {l: int(n * len(v) / total) for l, v in by_label.items()}
    for l in sorted(by_label, key=lambda l: -len(by_label[l]))[: n - sum(alloc.values())]:
        alloc[l] += 1
    idx = sorted(i for l, v in by_label.items() for i in rng.sample(v, alloc[l]))
    return [items[i] for i in idx], idx


def build_step0_data(train_pool, working_set, cv_sets: dict, dev, test,
                     p2_error_keys: set | None = None, screen_n: int = 2000,
                     screen_seed: int = 0) -> dict:
    for name, split in (("train_pool", train_pool), ("working_set", working_set),
                        ("dev", dev), ("test", test)):
        check_items(split, name)
    fold_of = assign_folds(working_set, cv_sets)
    demo_pool = build_demo_pool(train_pool, working_set)
    if p2_error_keys is not None:
        hit = sum(pair_key(it) in p2_error_keys for it in dev)
        if hit < 0.95 * len(p2_error_keys):
            raise ValueError(f"only {hit} of {len(p2_error_keys)} P2 error-sample pairs found in dev")
    screen, screen_idx = stratified_sample(dev, screen_n, screen_seed, exclude=p2_error_keys)

    manifest = {
        "sizes": {"train_pool": len(train_pool), "working_set": len(working_set),
                  "demo_pool": len(demo_pool), "dev": len(dev), "test": len(test),
                  "screen": len(screen)},
        "labels": {"working_set": label_counts(working_set), "demo_pool": label_counts(demo_pool),
                   "dev": label_counts(dev), "test": label_counts(test), "screen": label_counts(screen)},
        "cv_seeds": sorted(fold_of),
        "fold_sizes": {s: dict(sorted(Counter(f.tolist()).items())) for s, f in fold_of.items()},
        "screen": {"n": screen_n, "seed": screen_seed,
                   "excluded_p2_error_sample": p2_error_keys is not None,
                   "overlap_with_p2_error_sample": sum(pair_key(i) in (p2_error_keys or set()) for i in screen)},
        "demo_pool_overlap_with_working_set": len({pair_key(i) for i in demo_pool}
                                                  & {pair_key(i) for i in working_set}),
        "fingerprints": {"working_set": fingerprint(working_set), "dev": fingerprint(dev),
                         "test": fingerprint(test), "screen": fingerprint(screen),
                         "demo_pool": fingerprint(demo_pool)},
    }
    return {"working_set": list(working_set), "cv_sets": cv_sets, "fold_of": fold_of,
            "demo_pool": demo_pool, "dev": list(dev), "test": list(test),
            "screen": screen, "screen_dev_idx": screen_idx, "manifest": manifest}


def save_step0(data: dict, out_dir="data") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "step0_data.pkl", "wb") as f:
        pickle.dump(data, f)
    (out / "step0_manifest.json").write_text(
        json.dumps(data["manifest"], indent=2, default=lambda o: str(o)))
    # Tutorial-compatible layout: [ {fold: {"training": ..., "validation": ...}}, ... ] per seed
    with open(out / "cross_validation_sets.pkl", "wb") as f:
        pickle.dump([data["cv_sets"][s] for s in sorted(data["cv_sets"])], f)
    return out / "step0_data.pkl"


def load_step0(path="data/step0_data.pkl") -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
