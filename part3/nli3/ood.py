"""Step 5: out-of-domain evaluation on MultiNLI (Q4a — domain shift).

MNLI keeps SNLI's three labels and SNLI-style crowd annotation but swaps photo captions for ten
genres of written and spoken text, so the shift is in domain, not task. Both the matched and the
mismatched dev sets are OOD for us (we never train on MNLI). We score each system with its LOCKED
prompt, report overall + per-genre accuracy / macro-F1 and the drop from SNLI, and keep the per-item
predictions so the notebook can build the confusion and the in-domain-vs-OOD scatter.

Caveat to state: MNLI is in common instruction-tuning mixtures, so a zero-shot OOD edge may be
partly memorisation rather than generalisation (Madaan et al. 2024) — the LoRA-vs-zero-shot contrast
is the cleaner read of whether SNLI fine-tuning *transfers* or overfits SNLI's caption domain.

    python -m nli3.ood --model qwen-3b --which matched --calibrate --out results_p3/step5
    python -m nli3.ood --model qwen-3b --adapter lora-models/<run>/adapter --which both --out results_p3/step5
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from .evaluate import evaluate
from .fewshot import as_tuples, sample_demos
from .models import load_model, load_tokenizer, model_tag, versions
from .prompts import PromptConfig
from .scoring import predict_scores

MNLI_SPLITS = {"matched": "validation_matched", "mismatched": "validation_mismatched"}


def load_mnli(which: str, limit: int | None = None) -> list[dict]:
    """MNLI dev items with genre. label -1 (no gold) is dropped. Same label ids as SNLI."""
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/multi_nli", split=MNLI_SPLITS[which])
    items = []
    for r in ds:
        if r["label"] not in (0, 1, 2):
            continue
        items.append({"premise": r["premise"], "hypothesis": r["hypothesis"],
                      "label": int(r["label"]), "genre": r["genre"]})
        if limit and len(items) >= limit:
            break
    return items


def evaluate_ood(model, tok, items, cfg, calibrate=False, demos=(), batch_size=32) -> dict:
    """Overall + per-genre accuracy/macro-F1, confusion, and per-item preds."""
    res = predict_scores(model, tok, items, cfg, demos, batch_size=batch_size, progress=True)
    preds = res["pred"]
    if calibrate:
        from .calibrate import apply_calibration, content_free_probs
        p_cf = content_free_probs(model, tok, cfg, method="first_token", demos=demos)
        _, preds = apply_calibration(res["probs"], p_cf)
    gold = [it["label"] for it in items]
    overall = evaluate(gold, preds)

    by_g = defaultdict(lambda: ([], []))
    for it, p in zip(items, preds):
        by_g[it["genre"]][0].append(it["label"])
        by_g[it["genre"]][1].append(p)
    per_genre = {}
    for g in sorted(by_g):
        gold_g, pred_g = by_g[g]
        m = evaluate(gold_g, pred_g)
        per_genre[g] = {"n": len(gold_g), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
    return {"overall": overall, "per_genre": per_genre,
            "preds": [int(p) for p in preds], "gold": gold}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl", help="only needed for few-shot demos")
    ap.add_argument("--model", default="qwen-3b")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for zero/few-shot)")
    ap.add_argument("--which", default="both", choices=["matched", "mismatched", "both"])
    ap.add_argument("--template", default="snli_annotator")
    ap.add_argument("--verbalizer", default="letters")
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--shots_per_class", type=int, default=0)
    ap.add_argument("--demo_seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="cap items per set (dev/CPU)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="results_p3/step5")
    a = ap.parse_args(argv)

    cfg = PromptConfig(template=a.template, verbalizer=a.verbalizer, option_order=(0, 1, 2),
                       demo_placement="turns")
    demos = ()
    if a.shots_per_class:
        from .data import load_step0
        demos = as_tuples(sample_demos(load_step0(a.step0)["demo_pool"], a.shots_per_class, a.demo_seed))

    tok = load_tokenizer(a.model)
    model = load_model(a.model, adapter=a.adapter)
    kind = "lora" if a.adapter else (f"fewshot-k{a.shots_per_class}" if a.shots_per_class else "zeroshot")
    cal = "-cal" if a.calibrate else ""
    whichs = ["matched", "mismatched"] if a.which == "both" else [a.which]

    for w in whichs:
        items = load_mnli(w, a.limit)
        t0 = time.time()
        r = evaluate_ood(model, tok, items, cfg, calibrate=a.calibrate, demos=demos, batch_size=a.batch_size)
        r.update(model=a.model, system=f"{model_tag(a.model)}-{kind}{cal}", which=w, n=len(items),
                 seconds=round(time.time() - t0, 1), prompt_config=cfg.to_dict(), versions=versions())
        out = Path(a.out) / f"{model_tag(a.model)}_{kind}{cal}_{w}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(r, indent=2, default=str))
        print(f"{a.model} {kind}{cal} {w}: acc={r['overall']['accuracy']:.4f} "
              f"f1={r['overall']['macro_f1']:.4f}  n={len(items)}  -> {out}")


if __name__ == "__main__":
    main()
