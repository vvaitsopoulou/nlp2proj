"""Step 1: how to frame NLI as a prompt, measured three ways.

Q1 of the project asks "How do you frame classification as prompting?". We compare
three framings on the SAME anchor prompt and report the numbers that justify the choice:

  A  generate the label WORD   verbalizer="names", read the first word
  B  generate the letter       verbalizer="letters", read the first token (the tutorial's framing)
  C  score the option tokens    predict_scores: argmax over log p(A/B/C) -- the primary framing

What makes the comparison fair, and its one unavoidable confound:
  * B vs C is CONTROLLED: identical prompt (letters), identical options; they differ only in
    how the answer is read (autoregressive generation vs one scoring pass). So B-vs-C isolates
    "generate vs score".
  * A necessarily changes the answer space (words, shown as word options), so A-vs-(B/C) differs
    in both the prompt and the readout. A is included to show the natural, user-style framing is
    more fragile, not as a controlled contrast. We say so in the write-up.

Decision rule (pre-registered): choose the framing with no invalid outputs and a per-class
probability (needed for Step 2 calibration / option-order debiasing and Step 8 abstention),
provided it agrees with free generation where generation is valid, and is not slower. Scoring (C)
is expected to win; B is retained for the Step 2 decoding study and to replicate the tutorial.
"""
from __future__ import annotations

import time
from dataclasses import replace

from .evaluate import evaluate
from .prompts import PromptConfig, unpack
from .scoring import generate_answers, parse_answer, predict_scores


def _timed(fn):
    t0 = time.time()
    out = fn()
    return out, time.time() - t0


def compare_framings(model, tok, items, cfg: PromptConfig | None = None, batch_size: int = 16,
                     gen_tokens_letter: int = 5, gen_tokens_word: int = 8) -> dict:
    """Run framings A, B, C on `items` and return a comparison table plus raw predictions.

    cfg: the anchor prompt with verbalizer="letters" (A reuses it with verbalizer="names").
    Returns {"table": [rows], "raw": {...}} where each table row carries the metrics that
    decide the framing: accuracy, invalid_rate, and (for B) agreement with C on B-valid items.
    """
    cfg = cfg or PromptConfig()
    if cfg.verbalizer != "letters":
        raise ValueError("pass the letters anchor; A is derived from it with verbalizer='names'")
    gold = [unpack(it)[2] for it in items]
    n = len(items)

    # C: scoring (primary)
    sc, t_c = _timed(lambda: predict_scores(model, tok, items, cfg, batch_size=batch_size, progress=False))
    pred_c = sc["pred"]

    # B: generate a letter, same prompt as C
    genB, t_b = _timed(lambda: generate_answers(model, tok, items, cfg, batch_size=batch_size,
                                                max_new_tokens=gen_tokens_letter, progress=False))
    pred_b = [p[0] for p in genB["pred"]]

    # A: generate the label word (its own word-option prompt)
    cfg_a = replace(cfg, verbalizer="names")
    genA, t_a = _timed(lambda: generate_answers(model, tok, items, cfg_a, batch_size=batch_size,
                                                max_new_tokens=gen_tokens_word, progress=False))
    pred_a = [p[0] for p in genA["pred"]]
    # A with lenient parsing (a label name anywhere in the output), reported as a secondary number
    pred_a_lenient = [parse_answer(t[0], cfg_a, lenient=True) for t in genA["text"]]

    valid_b = [i for i in range(n) if pred_b[i] != -1]
    agree_bc = (sum(pred_b[i] == pred_c[i] for i in valid_b) / len(valid_b)) if valid_b else float("nan")

    def row(name, preds, seconds, extra=""):
        m = evaluate(gold, preds)
        return {"framing": name, "accuracy": round(m["accuracy"], 4),
                "invalid_rate": round(m["invalid_rate"], 4),
                "acc_on_valid": round(m["accuracy_on_valid"], 4),
                "items_per_s": round(n / seconds, 1), "note": extra}

    table = [
        row("C: score options", pred_c, t_c, "primary; gives per-class probabilities, 0 invalid by construction"),
        row("B: generate letter", pred_b, t_b, f"agrees with C on {agree_bc:.3f} of B-valid items"),
        row("A: generate word", pred_a, t_a, "natural phrasing; strict first-word parse"),
        row("A: generate word (lenient)", pred_a_lenient, t_a, "label name anywhere in the output"),
    ]
    return {"table": table, "bc_agreement": agree_bc,
            "raw": {"gold": gold, "pred_c": pred_c, "pred_b": pred_b, "pred_a": pred_a,
                    "pred_a_lenient": pred_a_lenient, "probs_c": sc["probs"],
                    "option_mass": sc["option_mass"], "texts_b": genB["text"], "texts_a": genA["text"]}}


def framing_markdown(result: dict, model_name: str = "") -> str:
    """A small markdown table for the notebook / blog."""
    head = f"**Framing comparison{(' — ' + model_name) if model_name else ''}**\n\n"
    cols = ["framing", "accuracy", "invalid_rate", "acc_on_valid", "items_per_s", "note"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in result["table"]:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return head + "\n".join(lines)


def main(argv=None):
    """CLI: run the framing study for one model on one split and save a JSON.

        python -m nli3.framing --model qwen-3b --split screen --out results_p3/framing
    """
    import argparse
    import json
    from pathlib import Path

    from .data import load_step0
    from .models import load_model, load_tokenizer, model_tag, versions
    from .predict import select_split

    ap = argparse.ArgumentParser(description="Step 1 framing study", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-0.5b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="screen", choices=["screen", "working_set", "fold", "dev"])
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=None, help="first N items only")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="results_p3/framing")
    a = ap.parse_args(argv)

    data = load_step0(a.step0)
    items, _ = select_split(data, a.split, a.cv_seed, a.fold)
    if a.n:
        items = items[: a.n]
    tok, model = load_tokenizer(a.model), load_model(a.model, adapter=a.adapter)
    res = compare_framings(model, tok, items, batch_size=a.batch_size)
    out = Path(a.out) / f"{model_tag(a.model)}_{a.split}_n{len(items)}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "framing.json").write_text(json.dumps(
        {"model": a.model, "split": a.split, "n": len(items), "table": res["table"],
         "bc_agreement": res["bc_agreement"], "versions": versions()}, indent=2))
    (out / "raw.json").write_text(json.dumps(res["raw"], indent=2, default=str))
    print(framing_markdown(res, a.model))
    print("->", out)


if __name__ == "__main__":
    main()
