"""Step 6 evaluation: flip rate / consistency of each system under meaning-preserving paraphrase.

Reads a paraphrase set built by paraphrase.py and, for one system (zero-shot / few-shot / LoRA),
scores the original pairs and the P'H / PH' / P'H' conditions, counting only pairs whose paraphrase
PASSED the meaning filter (else a flip could be correct). Metrics per condition: flip rate, accuracy
on original vs paraphrased, flips split wrong->right / right->wrong, and "consistent and correct".

    python -m nli3.step6 --paraset results_p3/step6/paraset_backtranslation.json \
        --model qwen-3b --calibrate --out results_p3/step6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .models import load_model, load_tokenizer, model_tag, versions
from .prompts import PromptConfig
from .scoring import predict_scores


def _acc(gold, pred):
    return sum(g == p for g, p in zip(gold, pred)) / max(1, len(gold))


def _score(model, tok, items, cfg, calibrate, batch_size):
    res = predict_scores(model, tok, items, cfg, (), batch_size=batch_size, progress=True)
    preds = res["pred"]
    if calibrate:
        from .calibrate import apply_calibration, content_free_probs
        p_cf = content_free_probs(model, tok, cfg, method="first_token")
        _, preds = apply_calibration(res["probs"], p_cf)
    return [int(p) for p in preds]


CONDITIONS = {
    "P'H": (lambda r: r["p_keep"], lambda r: (r["premise_para"], r["hypothesis"])),
    "PH'": (lambda r: r["h_keep"], lambda r: (r["premise"], r["hypothesis_para"])),
    "P'H'": (lambda r: r["p_keep"] and r["h_keep"], lambda r: (r["premise_para"], r["hypothesis_para"])),
}


def evaluate_paraphrase(model, tok, rows, cfg, calibrate=False, batch_size=32) -> dict:
    gold = [r["label"] for r in rows]
    orig_items = [{"premise": r["premise"], "hypothesis": r["hypothesis"], "label": r["label"]} for r in rows]
    orig_pred = _score(model, tok, orig_items, cfg, calibrate, batch_size)
    out = {"n": len(rows), "accuracy_original": round(_acc(gold, orig_pred), 4),
           "macro_f1_original": round(evaluate(gold, orig_pred)["macro_f1"], 4)}

    for name, (keep, make) in CONDITIONS.items():
        idx = [i for i, r in enumerate(rows) if keep(r)]
        if not idx:
            out[name] = {"n": 0}
            continue
        items = [{"premise": make(rows[i])[0], "hypothesis": make(rows[i])[1], "label": rows[i]["label"]}
                 for i in idx]
        cpred = _score(model, tok, items, cfg, calibrate, batch_size)
        o = [orig_pred[i] for i in idx]
        g = [gold[i] for i in idx]
        flips = sum(a != b for a, b in zip(o, cpred))
        w2r = sum((oa != gg) and (cb == gg) for oa, cb, gg in zip(o, cpred, g))
        r2w = sum((oa == gg) and (cb != gg) for oa, cb, gg in zip(o, cpred, g))
        cc = sum((oa == gg) and (cb == gg) for oa, cb, gg in zip(o, cpred, g))
        out[name] = {"n": len(idx), "flip_rate": round(flips / len(idx), 4),
                     "acc_original": round(_acc(g, o), 4), "acc_para": round(_acc(g, cpred), 4),
                     "wrong_to_right": w2r, "right_to_wrong": r2w,
                     "consistent_correct": round(cc / len(idx), 4)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paraset", required=True, help="json from paraphrase.py")
    ap.add_argument("--model", default="qwen-3b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--template", default="snli_annotator")
    ap.add_argument("--verbalizer", default="letters")
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="results_p3/step6")
    a = ap.parse_args(argv)

    ps = json.load(open(a.paraset))
    cfg = PromptConfig(template=a.template, verbalizer=a.verbalizer, option_order=(0, 1, 2),
                       demo_placement="turns")
    tok = load_tokenizer(a.model)
    model = load_model(a.model, adapter=a.adapter)
    kind = "lora" if a.adapter else "zeroshot"
    cal = "-cal" if a.calibrate else ""
    r = evaluate_paraphrase(model, tok, ps["rows"], cfg, a.calibrate, a.batch_size)
    r.update(system=f"{model_tag(a.model)}-{kind}{cal}", paraphraser=ps["method"],
             kept_premise=ps["kept_premise"], kept_hypothesis=ps["kept_hypothesis"], versions=versions())

    out = Path(a.out) / f"{model_tag(a.model)}_{kind}{cal}_{ps['method']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "flips.json").write_text(json.dumps(r, indent=2, default=str))
    line = "  ".join(f"{k} flip={r[k]['flip_rate']:.3f}" for k in CONDITIONS if r[k].get("n"))
    print(f"{r['system']} / {ps['method']}: acc_orig={r['accuracy_original']:.4f}  {line}  -> {out}")


if __name__ == "__main__":
    main()
