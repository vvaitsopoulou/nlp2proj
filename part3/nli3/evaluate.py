"""Evaluation (audit item 13).

The tutorial's evaluate_predictions scored -1 (unreadable output) as a fourth class:
macro precision then averaged over {-1, 0, 1, 2} with warnings, and the invalid rate
was never reported. Here invalid outputs count as wrong for accuracy, never as a
class, and the invalid rate is reported on its own.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

LABELS = ("entailment", "neutral", "contradiction")


def evaluate(gold, pred) -> dict:
    gold = np.asarray(gold, dtype=int)
    pred = np.asarray(pred, dtype=int)
    if gold.shape != pred.shape:
        raise ValueError(f"gold {gold.shape} and pred {pred.shape} differ")
    valid = pred != -1
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=[0, 1, 2], zero_division=0)
    confusion = np.zeros((3, 4), dtype=int)          # rows gold E/N/C; cols pred E/N/C/invalid
    for g, q in zip(gold, pred):
        confusion[g, q if q != -1 else 3] += 1
    dist = Counter(pred.tolist())
    n = len(gold)
    return {
        "n": int(n),
        "accuracy": float((pred == gold).mean()),                 # invalid counts as wrong
        "invalid_rate": float((~valid).mean()),
        "accuracy_on_valid": float((pred[valid] == gold[valid]).mean()) if valid.any() else float("nan"),
        "macro_f1": float(f1_score(gold, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "per_class": {LABELS[k]: {"precision": float(p[k]), "recall": float(r[k]),
                                  "f1": float(f[k]), "support": int(s[k])} for k in range(3)},
        "confusion": confusion.tolist(),
        "confusion_cols": list(LABELS) + ["invalid"],
        "pred_distribution": {**{LABELS[k]: dist.get(k, 0) / n for k in range(3)},
                              "invalid": dist.get(-1, 0) / n},
    }


def fold_accuracies(correct_by_wid, fold_of: dict) -> dict:
    """Per-fold accuracies from ONE pass over the 40k working set.

    correct_by_wid: array of 0/1 (or bool) indexed by working-set id (wid).
    fold_of:        {cv_seed: int array, fold index of each wid} from data.build_step0_data.
    Returns {cv_seed: [acc_fold0, ..., acc_fold4], "flat": [15 values, seed-major]}.
    Check the order against P2's *_raw.json vectors before pairing (see notebook).
    """
    correct = np.asarray(correct_by_wid, dtype=float)
    out, flat = {}, []
    for seed in sorted(fold_of):
        f = np.asarray(fold_of[seed])
        accs = [float(correct[f == k].mean()) for k in sorted(set(f.tolist()))]
        out[seed] = accs
        flat.extend(accs)
    out["flat"] = flat
    return out
