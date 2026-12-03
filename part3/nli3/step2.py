"""Step 2: prompt-sensitivity sweep (Q1 — instructions, demonstrations, decoding).

One axis varied at a time from a fixed anchor, screened on the 2k dev screening set, each
result reported as a SPREAD across reasonable alternatives rather than a single number
(Sclar et al. 2024; Mizrahi et al. 2024). Readout = option scoring (Step-1 decision), using
SEQUENCE scoring so the word verbalizer is scored on the full label, not its first sub-token.

Axes (each a one-variable change from the anchor):
  instruction            6 framings incl. irrelevant/misleading controls (Webson & Pavlick 2022)
                         and the SNLI-annotator convention (Proebsting & Poliak 2024)
  instruction_paraphrase 5 rewrites of the best template (multi-prompt robustness; feeds Step 6)
  verbalizer             letters / label names / yes-maybe-no (Step-1 handed us the word boost)
  option_order           all 6 orderings of the three options (option-letter bias, Zheng 2024)
  calibration            none / contextual calibration (Zhao 2021) — fixes Llama's neutral collapse
  shots                  0, 3, 6, 12, 24 balanced demonstrations (few-shot learning curve)
  which_demos            random-balanced / random-unbalanced / nearest-neighbour / hard, 5 draws
  demo_order             shuffle (5 seeds) / blocked / interleaved (Lu et al. 2022)
  demo_labels            gold / random / flipped (Min et al. 2022: format vs mapping)
  demo_placement         user-assistant turns / inside the system message (tutorial)
  decoding               greedy + temperature/top-p sampling, 5 samples (framing B, Q1 sampling)

Demos come only from the pool OUTSIDE the working set (keeps the free 15-fold vectors valid).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .calibrate import apply_calibration, content_free_probs
from .evaluate import evaluate
from .fewshot import as_tuples, sample_demos
from .prompts import (ALL_OPTION_ORDERS, INSTRUCTION_TEMPLATES, PARAPHRASE_TEMPLATES,
                      PromptConfig, build_messages, unpack)
from .retrieval import TfidfDemoRetriever, hard_pool, unbalanced_demos
from .scoring import generate_answers, predict_scores, predict_scores_messages


@dataclass
class S2:
    label: str = "anchor"
    template: str = "definitional"
    verbalizer: str = "letters"
    option_order: tuple = (0, 1, 2)
    demo_placement: str = "turns"
    method: str = "sequence"
    calibrate: bool = False
    n_per_class: int = 0
    demo_seed: int = 0
    demo_order: str = "shuffle"
    demo_labels: str = "gold"
    demo_select: str = "random_balanced"       # random_balanced/random_unbalanced/nn/hard
    decode: dict | None = None                 # set -> generation mode (framing B)

    def prompt(self) -> PromptConfig:
        return PromptConfig(self.template, self.verbalizer, tuple(self.option_order), self.demo_placement)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["option_order"] = list(self.option_order)
        return d


# --------------------------------------------------------------------------- demos
def build_shared_demos(s2: S2, ctx: dict) -> list[dict]:
    if s2.n_per_class == 0:
        return []
    pool = ctx["demo_pool"]
    if s2.demo_select == "random_unbalanced":
        return unbalanced_demos(pool, 3 * s2.n_per_class, s2.demo_seed, s2.demo_labels)
    if s2.demo_select == "hard":
        if "hard_pool" not in ctx:
            # relax the overlap threshold until every class has at least a few candidates,
            # so balanced sampling is always possible (on real SNLI 0.5 already suffices)
            chosen = pool
            for thr in (0.5, 0.7, 0.9, 1.0):
                cand = hard_pool(pool, max_overlap=thr)
                counts = Counter(unpack(it)[2] for it in cand)
                if all(counts[l] >= 8 for l in (0, 1, 2)):
                    chosen = cand
                    break
            ctx["hard_pool"] = chosen
        pool = ctx["hard_pool"]
    return sample_demos(pool, s2.n_per_class, s2.demo_seed, order=s2.demo_order, label_mode=s2.demo_labels)


# ------------------------------------------------------------------------- runner
def _decoding_metrics(gold, pred_samples):
    first = [s[0] for s in pred_samples]
    maj, agree = [], []
    for s in pred_samples:
        valid = [x for x in s if x != -1]
        if valid:
            c = Counter(valid)
            m = c.most_common(1)[0][0]
            maj.append(m)
            agree.append(c[m] / len(s))
        else:
            maj.append(-1)
            agree.append(0.0)
    return first, maj, float(np.mean(agree))


def run_config(model, tok, items, s2: S2, ctx: dict, batch_size: int = 16) -> dict:
    cfg = s2.prompt()
    gold = [unpack(it)[2] for it in items]
    out = {"label": s2.label, "config": s2.to_dict()}

    if s2.decode is not None:                           # --- decoding axis: generation (framing B)
        demos = build_shared_demos(s2, ctx)
        d = s2.decode
        res = generate_answers(model, tok, items, cfg, as_tuples(demos), batch_size=batch_size,
                               max_new_tokens=5, do_sample=d.get("do_sample", False),
                               temperature=d.get("temperature", 1.0), top_p=d.get("top_p", 1.0),
                               top_k=d.get("top_k", 0), num_samples=d.get("num_samples", 1),
                               seed=d.get("seed", 0), progress=False)
        first, maj, agreement = _decoding_metrics(gold, res["pred"])
        mf, mm = evaluate(gold, first), evaluate(gold, maj)
        out.update(accuracy=mf["accuracy"], invalid_rate=mf["invalid_rate"], macro_f1=mf["macro_f1"],
                   pred_distribution=mf["pred_distribution"], majority_accuracy=mm["accuracy"],
                   sample_agreement=agreement)
        return out

    # --- scoring axes ---
    if s2.demo_select == "nn" and s2.n_per_class > 0:   # per-item retrieved demos
        retr = ctx["retriever"]
        msgs = []
        for it in items:
            p, h, _ = unpack(it)
            d = retr.nearest(p, h, n=3 * s2.n_per_class, balanced=True)
            msgs.append(build_messages(p, h, cfg, as_tuples(d)))
        r = predict_scores_messages(model, tok, msgs, cfg, method=s2.method, batch_size=batch_size, progress=False)
        demos = []                                       # p_cf for nn uses no demos
    else:
        demos = build_shared_demos(s2, ctx)
        r = predict_scores(model, tok, items, cfg, demos=as_tuples(demos), method=s2.method,
                           batch_size=batch_size, progress=False)
    probs, preds = r["probs"], r["pred"]
    if s2.calibrate:
        p_cf = content_free_probs(model, tok, cfg, method=s2.method, demos=as_tuples(demos), batch_size=batch_size)
        cal, preds = apply_calibration(probs, p_cf)
        probs = cal.tolist()
        out["p_cf"] = [round(float(x), 4) for x in p_cf]
    m = evaluate(gold, preds)
    mass = [x for x in r["option_mass"] if x == x]          # drop NaN (sequence scoring has none)
    out.update(accuracy=m["accuracy"], invalid_rate=m["invalid_rate"], macro_f1=m["macro_f1"],
               pred_distribution=m["pred_distribution"],
               mean_option_mass=round(float(np.mean(mass)), 4) if mass else None,
               n_tokens_mean=round(float(np.mean(r["n_tokens"])), 1))
    return out


# --------------------------------------------------------------------------- axes
ANCHOR2 = S2(label="anchor")        # definitional · letters · 012 · turns · sequence · 0-shot


def axis(name: str) -> "OrderedDict[str, S2]":
    A = ANCHOR2
    def s(label, **kw):
        return S2(**{**asdict(A), "label": label, **kw})

    if name == "instruction":
        return OrderedDict((t, s(t + (" [anchor]" if t == "definitional" else ""), template=t))
                           for t in INSTRUCTION_TEMPLATES)
    if name == "instruction_paraphrase":
        return OrderedDict((t, s(t + (" [anchor]" if t == "definitional" else ""), template=t))
                           for t in PARAPHRASE_TEMPLATES)
    if name == "verbalizer":
        return OrderedDict((v, s(v + (" [anchor]" if v == "letters" else ""), verbalizer=v))
                           for v in ("letters", "names", "yesno"))
    if name == "option_order":
        return OrderedDict(("".join(map(str, o)) + (" [anchor]" if o == (0, 1, 2) else ""),
                            s("".join(map(str, o)), option_order=o)) for o in ALL_OPTION_ORDERS)
    if name == "calibration":
        return OrderedDict([("none [anchor]", s("none [anchor]")),
                            ("contextual", s("contextual", calibrate=True))])
    if name == "shots":
        return OrderedDict((f"{3*k}-shot" + (" [anchor]" if k == 0 else ""), s(f"{3*k}-shot", n_per_class=k))
                           for k in (0, 1, 2, 4, 8))
    if name == "which_demos":
        d = OrderedDict()
        for sel in ("random_balanced", "random_unbalanced", "hard"):
            for seed in range(5):
                d[f"{sel}-d{seed}"] = s(f"{sel}-d{seed}", n_per_class=2, demo_select=sel, demo_seed=seed)
        d["nn"] = s("nn", n_per_class=2, demo_select="nn")
        return d
    if name == "demo_order":
        d = OrderedDict()
        for seed in range(5):
            d[f"shuffle-d{seed}"] = s(f"shuffle-d{seed}", n_per_class=2, demo_order="shuffle", demo_seed=seed)
        d["blocked"] = s("blocked", n_per_class=2, demo_order="blocked")
        d["interleaved"] = s("interleaved", n_per_class=2, demo_order="interleaved")
        return d
    if name == "demo_labels":
        return OrderedDict((lm + (" [anchor]" if lm == "gold" else ""),
                            s(lm, n_per_class=2, demo_labels=lm)) for lm in ("gold", "random", "flipped"))
    if name == "demo_placement":
        return OrderedDict([("turns [anchor]", s("turns [anchor]", n_per_class=2, demo_placement="turns")),
                            ("system", s("system", n_per_class=2, demo_placement="system"))])
    if name == "decoding":
        d = OrderedDict([("greedy [anchor]", s("greedy [anchor]", decode={"do_sample": False, "num_samples": 1}))])
        for T in (0.3, 0.7, 1.0, 1.5):
            d[f"T{T}"] = s(f"T{T}", decode={"do_sample": True, "temperature": T, "top_p": 1.0, "num_samples": 5, "seed": 0})
        d["T0.7-p0.9"] = s("T0.7-p0.9", decode={"do_sample": True, "temperature": 0.7, "top_p": 0.9, "num_samples": 5, "seed": 0})
        return d
    raise ValueError(f"unknown axis {name!r}")


AXES = ["instruction", "instruction_paraphrase", "verbalizer", "option_order", "calibration",
        "shots", "which_demos", "demo_order", "demo_labels", "decoding"]   # demo_placement optional


# ----------------------------------------------------------------------- summarise
def group_spread(results: list[dict], group_of) -> list[dict]:
    """Group rows by group_of(label) and report mean/min/max accuracy across the group's draws."""
    groups = {}
    for r in results:
        groups.setdefault(group_of(r["label"]), []).append(r["accuracy"])
    return [{"group": g, "mean_acc": round(float(np.mean(v)), 4), "min": round(min(v), 4),
             "max": round(max(v), 4), "spread": round(max(v) - min(v), 4), "n": len(v)}
            for g, v in groups.items()]


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    from .data import load_step0
    from .models import load_model, load_tokenizer, model_tag, versions
    from .predict import select_split

    ap = argparse.ArgumentParser(description="Step 2 prompt-sensitivity sweep",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-0.5b")
    ap.add_argument("--axis", required=True, choices=AXES + ["demo_placement"])
    ap.add_argument("--split", default="screen", choices=["screen", "working_set", "fold"])
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=None, help="first N items (smoke runs)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="results_p3/step2")
    a = ap.parse_args(argv)

    data = load_step0(a.step0)
    items, _ = select_split(data, a.split, a.cv_seed, a.fold)
    if a.n:
        items = items[: a.n]
    ctx = {"demo_pool": data["demo_pool"]}
    specs = axis(a.axis)
    if any(sp.demo_select == "nn" for sp in specs.values()):
        ctx["retriever"] = TfidfDemoRetriever(data["demo_pool"])

    tok, model = load_tokenizer(a.model), load_model(a.model)
    results = []
    for label, sp in specs.items():
        r = run_config(model, tok, items, sp, ctx, batch_size=a.batch_size)
        results.append(r)
        print(f"  {label:22s} acc={r['accuracy']:.4f} invalid={r.get('invalid_rate',0):.3f}"
              + (f" maj={r['majority_accuracy']:.4f} agree={r['sample_agreement']:.3f}"
                 if "majority_accuracy" in r else ""))
    out = Path(a.out) / f"{model_tag(a.model)}_{a.axis}_{a.split}_n{len(items)}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"axis": a.axis, "model": a.model, "n": len(items), "results": results, "versions": versions()}, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
