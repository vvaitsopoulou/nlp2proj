"""Step 7: adversarial stress tests (Q4c).

Three tests, all inference (no new training):
  - Breaking NLI (Glockner et al. 2018): lexical-knowledge pairs where a single word is swapped for a
    synonym / antonym / co-hyponym / number. This is where P2 failed for a reason we diagnosed
    (antonyms sit next to synonyms in GloVe space) and where pretraining should help most. Same 8,193
    pairs and P2 grouping, so the numbers are directly comparable. 87% are contradiction, so the
    per-GROUP accuracy (esp. antonyms) is the signal, not overall accuracy.
  - Swap symmetry (Wang et al. 2019): if P contradicts H then H contradicts P (and neutral is
    symmetric); entailment need not survive. Swap the two sentences and report, per gold class, how
    often the prediction is preserved. Tests logic, needs no new data.
  - Hypothesis-only probe (continues P2 Ext): blank the premise. Accuracy far above 33% = the model
    is reading hypothesis artifacts.

    python -m nli3.stress --model qwen-3b --adapter <dir> --test breaking --bnli data/breaking_nli.jsonl --out results_p3/step7
    python -m nli3.stress --model qwen-3b --adapter <dir> --test swap --out results_p3/step7
    python -m nli3.stress --model qwen-3b --adapter <dir> --test hyponly --out results_p3/step7
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .evaluate import evaluate
from .models import load_model, load_tokenizer, model_tag, versions
from .prompts import PromptConfig
from .scoring import predict_scores

LABEL_ID = {"entailment": 0, "neutral": 1, "contradiction": 2}

# Breaking-NLI category -> reporting group (matches P2's bnli_data.py; counts verified vs P2 export)
BNLI_GROUP = {
    "synonyms": "synonyms (->entail)",
    "antonyms": "antonyms (->contra)", "antonyms_wordnet": "antonyms (->contra)",
    "cardinals": "numeric (->contra)", "ordinals": "numeric (->contra)",
    "colors": "co-hyponym (->contra)", "countries": "co-hyponym (->contra)",
    "drinks": "co-hyponym (->contra)", "instruments": "co-hyponym (->contra)",
    "materials": "co-hyponym (->contra)", "nationalities": "co-hyponym (->contra)",
    "planets": "co-hyponym (->contra)", "rooms": "co-hyponym (->contra)",
    "vegetables": "co-hyponym (->contra)",
}


def _predict(model, tok, items, cfg, calibrate, batch_size):
    res = predict_scores(model, tok, items, cfg, (), batch_size=batch_size, progress=True)
    preds = res["pred"]
    if calibrate:
        from .calibrate import apply_calibration, content_free_probs
        p_cf = content_free_probs(model, tok, cfg, method="first_token")
        _, preds = apply_calibration(res["probs"], p_cf)
    return [int(p) for p in preds]


# --------------------------------------------------------------- Breaking NLI
def load_breaking_nli(path=None) -> list[dict]:
    """Glockner 8,193 pairs (sentence1, sentence2, gold_label, category). Reads a local jsonl if
    `path` exists, else pulls the mirror `pietrolesci/breaking_nli` from the HF hub."""
    if path and Path(path).exists():
        with open(path) as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
    else:
        from datasets import load_dataset
        rows = [dict(r) for r in load_dataset("pietrolesci/breaking_nli", split="all")]
    items = []
    for r in rows:
        gold = r.get("gold_label", r.get("label"))
        if isinstance(gold, int):
            gold = ["entailment", "neutral", "contradiction"][gold]
        if gold not in LABEL_ID:
            continue
        cat = r.get("category", "unknown")
        items.append({"premise": r.get("sentence1", r.get("premise")),
                      "hypothesis": r.get("sentence2", r.get("hypothesis")),
                      "label": LABEL_ID[gold], "category": cat,
                      "group": BNLI_GROUP.get(cat, "other")})
    return items


def breaking_nli_eval(model, tok, items, cfg, calibrate=False, batch_size=32) -> dict:
    preds = _predict(model, tok, items, cfg, calibrate, batch_size)
    gold = [it["label"] for it in items]
    out = {"n": len(items), "overall_accuracy": evaluate(gold, preds)["accuracy"]}
    # per group and per category
    for key in ("group", "category"):
        agg = defaultdict(lambda: ([], []))
        for it, p in zip(items, preds):
            agg[it[key]][0].append(it["label"])
            agg[it[key]][1].append(p)
        out[f"per_{key}"] = {k: {"n": len(g), "accuracy": round(sum(a == b for a, b in zip(g, pr)) / len(g), 4)}
                             for k, (g, pr) in sorted(agg.items())}
    dist = [0, 0, 0]
    for p in preds:
        dist[p] += 1
    out["pred_distribution"] = {"entailment": round(dist[0] / len(preds), 4),
                                "neutral": round(dist[1] / len(preds), 4),
                                "contradiction": round(dist[2] / len(preds), 4)}
    return out


# --------------------------------------------------------------- swap symmetry
def swap_eval(model, tok, items, cfg, calibrate=False, batch_size=32) -> dict:
    """Swap premise<->hypothesis; report per gold class how often the prediction is preserved.
    Contradiction and neutral are symmetric (should be preserved); entailment need not be."""
    orig = _predict(model, tok, items, cfg, calibrate, batch_size)
    swapped_items = [{"premise": it["hypothesis"], "hypothesis": it["premise"], "label": it["label"]}
                     for it in items]
    swp = _predict(model, tok, swapped_items, cfg, calibrate, batch_size)
    names = ["entailment", "neutral", "contradiction"]
    out = {"n": len(items)}
    by_c = defaultdict(lambda: [0, 0])
    for it, o, s in zip(items, orig, swp):
        by_c[it["label"]][0] += 1
        by_c[it["label"]][1] += int(o == s)
    out["preserved_by_gold"] = {names[c]: {"n": by_c[c][0], "preserved": round(by_c[c][1] / by_c[c][0], 4)}
                                for c in sorted(by_c)}
    return out


# ----------------------------------------------------------- hypothesis-only probe
def premise_blank_eval(model, tok, items, cfg, calibrate=False, batch_size=32) -> dict:
    """Blank the premise. Accuracy far above 1/3 => the model is reading hypothesis cues."""
    blanked = [{"premise": "N/A", "hypothesis": it["hypothesis"], "label": it["label"]} for it in items]
    preds = _predict(model, tok, blanked, cfg, calibrate, batch_size)
    gold = [it["label"] for it in items]
    m = evaluate(gold, preds)
    return {"n": len(items), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "above_chance": round(m["accuracy"] - 1 / 3, 4)}


def _eval_items(step0, per_class, seed):
    from .paraphrase import sample_pairs
    return sample_pairs(step0, 0, 0, per_class, seed)


def main(argv=None):
    from .data import load_step0

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-3b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--test", required=True, choices=["breaking", "swap", "hyponly"])
    ap.add_argument("--bnli", default=None, help="local Glockner jsonl; omit to pull from HF hub")
    ap.add_argument("--template", default="snli_annotator")
    ap.add_argument("--verbalizer", default="letters")
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--per_class", type=int, default=500, help="sample size for swap/hyponly (fold-0 val)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="results_p3/step7")
    a = ap.parse_args(argv)

    cfg = PromptConfig(template=a.template, verbalizer=a.verbalizer, option_order=(0, 1, 2), demo_placement="turns")
    tok = load_tokenizer(a.model)
    model = load_model(a.model, adapter=a.adapter)
    kind = "lora" if a.adapter else "zeroshot"
    cal = "-cal" if a.calibrate else ""

    if a.test == "breaking":
        items = load_breaking_nli(a.bnli)
        r = breaking_nli_eval(model, tok, items, cfg, a.calibrate, a.batch_size)
        headline = f"overall={r['overall_accuracy']:.4f}  " + "  ".join(
            f"{g.split()[0]}={v['accuracy']:.3f}" for g, v in r["per_group"].items())
    elif a.test == "swap":
        items = _eval_items(load_step0(a.step0), a.per_class, 0)
        r = swap_eval(model, tok, items, cfg, a.calibrate, a.batch_size)
        headline = "  ".join(f"{c[:5]}={v['preserved']:.3f}" for c, v in r["preserved_by_gold"].items())
    else:  # hyponly
        items = _eval_items(load_step0(a.step0), a.per_class, 0)
        r = premise_blank_eval(model, tok, items, cfg, a.calibrate, a.batch_size)
        headline = f"blanked-premise acc={r['accuracy']:.4f} (above chance {r['above_chance']:+.4f})"

    r.update(system=f"{model_tag(a.model)}-{kind}{cal}", test=a.test, versions=versions())
    out = Path(a.out) / f"{model_tag(a.model)}_{kind}{cal}_{a.test}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(r, indent=2, default=str))
    print(f"{r['system']} / {a.test}: {headline}  -> {out}")


if __name__ == "__main__":
    main()
