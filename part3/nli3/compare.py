"""Step 4: cross-project comparison, uncertainty and figures (Q3).

Every system (P1 sparse, P2 pooled/recurrent/hypothesis-only, P3 zero/few-shot/probe/LoRA/full-FT)
is scored on the SAME 15 working-set folds, and each gap is reported as a paired difference with a
Bayesian interval, next to what the system cost. The fold comparison is the Benavoli correlated-t
test (Benavoli, Corani, Demsar, Zaffalon 2017) with the Project-1/2 convention: rho = 0.2, ROPE = 0.005.
On the held-out test split (used once) we switch to a paired bootstrap CI and an exact McNemar test.

This module is analysis-only (no GPU). The 15-fold vectors are produced by predict.py / finetune.py
(see run_step4_vast.sh); the P1/P2 vectors are loaded from the files those projects saved.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ Benavoli test
def correlated_t_test(diffs, rho: float = 0.2, rope: float = 0.005) -> dict:
    """Bayesian correlated-t test on paired per-fold differences (diff = acc_A - acc_B).

    The CV folds overlap, so the plain t-test underestimates variance; the correlated-t
    correction inflates the scale by (1/n + rho/(1-rho)). The posterior for the mean
    difference is Student-t(df = n-1, loc = mean, scale = sqrt(var * (1/n + rho/(1-rho)))).
    Returns the three posterior masses: left = P(B better), rope = P(equivalent), right = P(A better).
    """
    from scipy import stats

    x = np.asarray(diffs, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("need at least 2 folds")
    mean = float(x.mean())
    var = float(x.var(ddof=1))
    if var == 0.0:                                   # all folds identical: a point mass
        inside = abs(mean) <= rope
        return {"mean": mean, "n": n, "scale": 0.0, "df": n - 1,
                "p_left": float(mean < -rope), "p_rope": float(inside), "p_right": float(mean > rope)}
    scale = np.sqrt(var * (1.0 / n + rho / (1.0 - rho)))
    df = n - 1
    p_left = float(stats.t.cdf((-rope - mean) / scale, df))
    p_right = float(1.0 - stats.t.cdf((rope - mean) / scale, df))
    return {"mean": mean, "n": n, "scale": float(scale), "df": df,
            "p_left": p_left, "p_rope": float(1.0 - p_left - p_right), "p_right": p_right}


def verdict(res: dict, a: str = "A", b: str = "B", thresh: float = 0.95) -> str:
    """One-line reading of a correlated-t result."""
    for p, msg in ((res["p_right"], f"{a} > {b}"), (res["p_rope"], f"{a} ~ {b} (practically equal)"),
                   (res["p_left"], f"{b} > {a}")):
        if p >= thresh:
            return f"decisive: {msg}  (p={p:.3f})"
    top = max(("p_right", "p_rope", "p_left"), key=lambda k: res[k])
    name = {"p_right": f"{a} > {b}", "p_rope": f"{a} ~ {b}", "p_left": f"{b} > {a}"}[top]
    return f"inconclusive, leaning {name}  (p={res[top]:.3f})"


# --------------------------------------------------------------- vector loaders
def working_set_vector(metrics_path) -> list[float]:
    """The free 15-fold vector from a predict.py --split working_set run (seed-major 'flat')."""
    m = json.load(open(metrics_path))
    fa = m.get("fold_accuracies")
    if fa is None:
        raise ValueError(f"{metrics_path} has no fold_accuracies (run --split working_set, no --limit)")
    return list(fa["flat"])


def collect_fold_vector(pred_root, match, seeds=(0, 3, 5), folds=(0, 1, 2, 3, 4)) -> list[float]:
    """Assemble a seed-major 15-vector from per-fold predict runs (LoRA: one adapter per fold).

    `match(args) -> bool` picks the runs belonging to one system (e.g. right model + adapter).
    Looks through pred_root/*/metrics.json, keys by (cv_seed, fold), returns them in P2 order.
    """
    by_sf = {}
    for mp in Path(pred_root).glob("*/metrics.json"):
        m = json.load(open(mp))
        args = m.get("args", {})
        if args.get("split") == "fold" and match(args):
            by_sf[(args["cv_seed"], args["fold"])] = m["accuracy"]
    vec, missing = [], []
    for s in seeds:
        for f in folds:
            (vec.append(by_sf[(s, f)]) if (s, f) in by_sf else missing.append((s, f)))
    if missing:
        raise ValueError(f"missing folds {missing} under {pred_root} for this system")
    return vec


def load_item_correct(predictions_jsonl) -> dict[int, int]:
    """id -> 1 if the system got that item right. For the test-set McNemar / bootstrap."""
    out = {}
    with open(predictions_jsonl) as f:
        for line in f:
            r = json.loads(line)
            out[int(r["id"])] = int(r["pred"] == r["label"])
    return out


def align(*correct_maps) -> np.ndarray:
    """Stack several id->correct maps into a [systems, n_common] 0/1 array over shared ids."""
    ids = sorted(set.intersection(*(set(m) for m in correct_maps)))
    return np.array([[m[i] for i in ids] for m in correct_maps])


# --------------------------------------------------------------- test-set stats
def bootstrap_diff_ci(correct_a, correct_b, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Paired bootstrap CI for (acc_a - acc_b) over the same items."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(a.mean() - b.mean()), "lo": float(lo), "hi": float(hi),
            "p_boot_gt0": float((diffs > 0).mean())}


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact (binomial) McNemar test on the discordant pairs."""
    from scipy import stats

    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    b_only = int(((a == 1) & (b == 0)).sum())        # A right, B wrong
    c_only = int(((a == 0) & (b == 1)).sum())        # A wrong, B right
    n = b_only + c_only
    p = 1.0 if n == 0 else float(stats.binomtest(min(b_only, c_only), n, 0.5).pvalue)
    return {"a_only": b_only, "b_only": c_only, "n_discordant": n, "p_value": p}


# --------------------------------------------------------------- pairwise table
def compare_table(systems: dict, baselines, rho: float = 0.2, rope: float = 0.005):
    """Benavoli posteriors for every system vs every baseline. systems: {name: 15-vector}."""
    import pandas as pd

    rows = []
    for sname, svec in systems.items():
        for bname in baselines:
            if bname == sname or bname not in systems:
                continue
            d = np.asarray(svec) - np.asarray(systems[bname])
            r = correlated_t_test(d, rho, rope)
            rows.append({"system": sname, "vs": bname, "mean_acc": round(np.mean(svec), 4),
                         "delta": round(r["mean"], 4), "P(sys>base)": round(r["p_right"], 3),
                         "P(rope)": round(r["p_rope"], 3), "P(base>sys)": round(r["p_left"], 3),
                         "verdict": verdict(r, sname, bname)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- figures
def plot_forest(systems: dict, rope: float = 0.005, ax=None, order=None):
    """Fold-mean accuracy with a correlated-t 95% interval per system (the box-and-points view)."""
    import matplotlib.pyplot as plt
    from scipy import stats

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.5 * len(systems) + 1))
    names = order or sorted(systems, key=lambda k: np.mean(systems[k]))
    for i, name in enumerate(names):
        v = np.asarray(systems[name])
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(v.mean(), i, xerr=half, fmt="o", capsize=3)
        ax.scatter(v, [i] * len(v), s=10, alpha=0.3, color="gray")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("working-set fold accuracy"); ax.grid(alpha=0.3, axis="x")
    return ax


def plot_trajectory(curves: dict, points: dict = None, ax=None):
    """Learning curves (dict name -> (sizes, accs)) plus zero/few-shot as points at x=0, x=k."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    for name, (xs, ys) in curves.items():
        ax.plot(xs, ys, marker="o", label=name)
    for name, (x, y) in (points or {}).items():
        ax.scatter([x], [y], marker="*", s=120, zorder=5, label=name)
    ax.set_xscale("symlog"); ax.set_xlabel("training examples"); ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    return ax


def plot_accuracy_vs_compute(points: dict, ax=None):
    """points: {name: (gpu_hours, accuracy)}. Marks the efficient frontier (the resource argument)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    names = list(points)
    xs = np.array([points[n][0] for n in names]); ys = np.array([points[n][1] for n in names])
    ax.scatter(xs, ys)
    for n, x, y in zip(names, xs, ys):
        ax.annotate(n, (x, y), fontsize=8, xytext=(4, 2), textcoords="offset points")
    order = np.argsort(xs)                            # frontier: best accuracy at each cost so far
    best, front = -np.inf, []
    for i in order:
        if ys[i] > best:
            best = ys[i]; front.append(i)
    ax.plot(xs[front], ys[front], "--", color="green", alpha=0.6, label="efficient frontier")
    ax.set_xscale("log"); ax.set_xlabel("GPU-hours (log)"); ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    return ax


def plot_prompt_strip(spreads: dict, ax=None):
    """One dot per prompt variant (template/order/demo draw) per model — the Step-2 sensitivity bar."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.6 * len(spreads) + 1))
    for i, (name, vals) in enumerate(spreads.items()):
        vals = np.asarray(vals)
        ax.scatter(vals, [i] * len(vals), alpha=0.5)
        ax.scatter([vals.mean()], [i], marker="|", s=400, color="black")
    ax.set_yticks(range(len(spreads))); ax.set_yticklabels(list(spreads))
    ax.set_xlabel("accuracy across prompt variants"); ax.grid(alpha=0.3, axis="x")
    return ax
