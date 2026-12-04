import os
import json
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)



def evaluate_predictions(output_path, model_name, instruction_type,
                         print_results=True, show_confusion=False, labels=None):
    """Per-fold classification scores for one model + instruction type.

    Macro metrics are computed over the real classes only, so invalid
    outputs (-1) count as wrong for their true class but do not create a
    fake extra class that drags the macro average down. The share of invalid
    outputs is reported separately. labels: the real classes (default: those
    found in the gold labels, e.g. [0,1,2] for NLI, [0,1,2,3] for AG News).
    """
    files = [f for f in os.listdir(output_path)
             if f.startswith(model_name + "_") and f"_{instruction_type}_" in f
             and f.endswith(".json")]
    files.sort(key=lambda f: int(f.rsplit("_", 1)[-1].replace(".json", "")))

    dict_performance = {}
    for fname in files:
        fold = fname.rsplit("_", 1)[-1].replace(".json", "")
        with open(os.path.join(output_path, fname)) as f:
            data = json.load(f)

        preds = [v["predicted_label"] for v in data.values()]
        gold = [v["label"] for v in data.values()]

        LABELS = labels if labels is not None else sorted({g for g in gold})
        kw = dict(labels=LABELS, average="macro", zero_division=0)
        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, **kw),
            "recall": recall_score(gold, preds, **kw),
            "f1": f1_score(gold, preds, **kw),
            "invalid_rate": sum(p == -1 for p in preds) / len(preds),
            # rows = gold, columns = predicted (-1 included as last column)
            "confusion": confusion_matrix(gold, preds, labels=LABELS + [-1])[:len(LABELS)],
        }

    if print_results:
        for fold, r in dict_performance.items():
            print(f"Fold {fold}:")
            for m in ["accuracy", "precision", "recall", "f1", "invalid_rate"]:
                print(f"  {m:<12} {r[m]:.4f}")
            if show_confusion:
                print("  confusion (rows=gold, cols=pred (last col = invalid)):")
                print(r["confusion"])
            print("--------------------------------")
        if len(dict_performance) > 1:
            print("Mean ± std over folds:")
            for m in ["accuracy", "precision", "recall", "f1", "invalid_rate"]:
                vals = np.array([r[m] for r in dict_performance.values()])
                print(f"  {m:<12} {vals.mean():.4f} ± {vals.std():.4f}")

    return dict_performance