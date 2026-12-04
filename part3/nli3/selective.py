"""Step 8: selective prediction with a consistency signal (Q5 + Extra Mile option A).

The mitigation argued for Q5: let the model abstain when its answer is unstable across
meaning-preserving prompt rewrites. A prediction driven by surface cues (a give-away word, an
option letter) should wobble when the wording changes but the meaning doesn't; a prediction
grounded in meaning should hold. So disagreement flags the errors that matter. It needs no
training and reuses the Step-2 instruction rewrites. The known failure (reported, not hidden): a
model that is confidently AND consistently wrong agrees with itself, so consistency can't catch it.

We compare confidence estimators by risk-coverage: MaxProb and margin/entropy (Varshney 2022 --
a strong baseline) vs prompt-agreement (Portillo Wightman 2023). Metrics: AURC (area under the
risk-coverage curve, lower = better), accuracy at 80% coverage, and ECE.

    python -m nli3.selective --model qwen-3b --calibrate --set snli --limit 1500 --out results_p3/step8
    python -m nli3.selective --model qwen-3b --adapter <dir> --set breaking --out results_p3/step8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# meaning-preserving instruction rewrites for the agreement signal (NOT the adversarial controls)
AGREEMENT_TEMPLATES = ["snli_annotator", "definitional", "minimal", "expert",
                       "def_para_1", "def_para_2", "def_para_3", "def_para_4", "def_para_5"]


# ------------------------------------------------------- confidence estimators
def maxprob(probs):
    return np.asarray(probs).max(-1)


def margin(probs):
    p = np.sort(np.asarray(probs), -1)
    return p[..., -1] - p[..., -2]


def neg_entropy(probs):
    p = np.clip(np.asarray(probs), 1e-9, 1)
    return (p * np.log(p)).sum(-1)      # higher (less negative) = more confident


# --------------------------------------------------------- risk-coverage / ECE
def risk_coverage(conf, correct):
    """Sort by confidence desc; return coverage grid, risk (error rate) at each, and AURC."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, int)
    order = np.argsort(-conf)
    err = 1 - correct[order]
    n = len(err)
    cum_err = np.cumsum(err)
    coverage = np.arange(1, n + 1) / n
    risk = cum_err / np.arange(1, n + 1)
    aurc = float(np.sum((risk[1:] + risk[:-1]) / 2 * np.diff(coverage)))   # trapezoid area (lower better)
    return coverage, risk, aurc


def acc_at_coverage(conf, correct, cov=0.8):
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, int)
    k = max(1, int(round(cov * len(conf))))
    keep = np.argsort(-conf)[:k]
    return float(correct[keep].mean())


def ece(conf, correct, bins=10):
    """Expected calibration error (conf must be a probability, e.g. MaxProb)."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, int)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


# ------------------------------------------------------------- confidence run
def _load_set(which, step0, limit):
    if which == "snli":
        from .data import load_step0
        from .prompts import unpack
        val = load_step0(step0)["cv_sets"][0][0]["validation"]
        if limit:
            val = val[:limit]
        return [{"premise": p, "hypothesis": h, "label": y} for p, h, y in (unpack(it) for it in val)]
    if which in ("mnli", "mnli_mismatched"):
        from .ood import load_mnli
        return load_mnli("mismatched", limit)
    if which == "breaking":
        from .stress import load_breaking_nli
        return load_breaking_nli()
    raise ValueError(which)


def confidence_run(model, tok, items, verbalizer, calibrate, batch_size, templates=AGREEMENT_TEMPLATES):
    """Score the primary template (for the class probabilities) and every agreement template
    (for prompt-agreement). Returns per-item records."""
    from .prompts import TEMPLATES, PromptConfig
    from .scoring import predict_scores

    templates = [t for t in templates if t in TEMPLATES]
    gold = [it["label"] for it in items]

    def score(template):
        cfg = PromptConfig(template=template, verbalizer=verbalizer, option_order=(0, 1, 2), demo_placement="turns")
        res = predict_scores(model, tok, items, cfg, (), batch_size=batch_size, progress=True)
        preds = res["pred"]
        probs = res["probs"]
        if calibrate:
            from .calibrate import apply_calibration, content_free_probs
            p_cf = content_free_probs(model, tok, cfg, method="first_token")
            cal, preds = apply_calibration(probs, p_cf)
            probs = cal.tolist()
        return [int(p) for p in preds], [list(map(float, pr)) for pr in probs]

    primary_pred, primary_probs = score(templates[0])
    all_preds = [primary_pred]
    for t in templates[1:]:
        all_preds.append(score(t)[0])
    all_preds = np.array(all_preds)                 # [n_templates, n_items]
    agree = (all_preds == all_preds[0]).mean(0)     # fraction agreeing with the primary

    recs = []
    for i in range(len(items)):
        recs.append({"gold": gold[i], "pred": primary_pred[i], "probs": primary_probs[i],
                     "correct": int(primary_pred[i] == gold[i]), "prompt_agreement": float(agree[i])})
    return recs


def main(argv=None):
    from .models import load_model, load_tokenizer, model_tag, versions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-3b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--set", required=True, choices=["snli", "mnli", "breaking"])
    ap.add_argument("--verbalizer", default="letters")
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--out", default="results_p3/step8")
    a = ap.parse_args(argv)

    items = _load_set(a.set, a.step0, a.limit)
    tok = load_tokenizer(a.model)
    model = load_model(a.model, adapter=a.adapter)
    recs = confidence_run(model, tok, items, a.verbalizer, a.calibrate, a.batch_size)
    kind = "lora" if a.adapter else "zeroshot"
    cal = "-cal" if a.calibrate else ""
    system = f"{model_tag(a.model)}-{kind}{cal}"

    mp = maxprob([r["probs"] for r in recs])
    correct = [r["correct"] for r in recs]
    out = {"system": system, "set": a.set, "n": len(recs),
           "accuracy": float(np.mean(correct)),
           "aurc_maxprob": risk_coverage(mp, correct)[2],
           "aurc_prompt_agree": risk_coverage([r["prompt_agreement"] for r in recs], correct)[2],
           "ece_maxprob": ece(mp, correct), "acc@80_maxprob": acc_at_coverage(mp, correct),
           "acc@80_prompt_agree": acc_at_coverage([r["prompt_agreement"] for r in recs], correct),
           "records": recs, "versions": versions()}
    d = Path(a.out) / f"{system}_{a.set}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "confidence.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"{system} / {a.set}: acc={out['accuracy']:.3f}  AURC maxprob={out['aurc_maxprob']:.4f} "
          f"prompt-agree={out['aurc_prompt_agree']:.4f}  -> {d}")


if __name__ == "__main__":
    main()
