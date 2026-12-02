"""Step 1: a data-contamination probe for SNLI (Q1 asks us to trust the zero-shot numbers).

Why this exists
---------------
Instruction-tuning mixtures such as the Flan Collection include SNLI, MNLI and ANLI, and the
post-training data of Qwen and Llama is not public. So a strong zero-shot SNLI score could be
partly memorisation rather than inference, and we should check before we trust it.

Method (guided vs general completion, after Golchin & Surdeanu 2024, "Time Travel in LLMs")
------------------------------------------------------------------------------------------
For each (premise, hypothesis, label) item we ask the model to PRODUCE the hypothesis two ways:

  guided   the prompt names the dataset and the split ("...the exact hypothesis from the SNLI
           <split> set...") -- this can only help if the model has memorised the specific pair.
  control  the same request with no dataset identity ("...write a short sentence that <relation>
           the premise...") -- a model that understands NLI can do this from the premise alone.

We then measure overlap of each generated hypothesis with the GOLD hypothesis (ROUGE-L and a
token-level F1). If guided overlap is clearly above control overlap, the model is reproducing
stored SNLI text, i.e. contamination. The gap (guided - control) is the statistic; the absolute
level is not, because SNLI hypotheses are short and templatic so some overlap is expected by chance.

Honest limitations (state these to the TA)
-------------------------------------------
* A positive result shows the model has seen SNLI *pairs*; it does not prove the test LABELS were
  memorised, so it does not by itself invalidate the accuracy numbers.
* A null result does not prove the data is clean: the model may have seen it but not verbatim, or
  may decline to reproduce it.
* SNLI hypotheses are short; ROUGE on short strings is noisy. We report a distribution and a
  bootstrap CI on the gap, not a single number, and show example generations.
For context, Madaan et al. (2024) found contamination had little effect on NLI scores for the
Llama-3.1 and Mistral models they tested; we report this probe as one signal, not a verdict.
"""
from __future__ import annotations

import re

import numpy as np
import torch

from .models import encode_prompt
from .prompts import LABELS, unpack
from .scoring import _left_pad, make_generation_config

RELATION = {0: "is definitely true given", 1: "might or might not be true given",
            2: "is definitely false given"}


# --------------------------------------------------------------- overlap metrics (no deps)
def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 (longest-common-subsequence based), 0..1."""
    p, r = _toks(pred), _toks(ref)
    l = _lcs(p, r)
    if l == 0:
        return 0.0
    prec, rec = l / len(p), l / len(r)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred: str, ref: str) -> float:
    """Bag-of-tokens F1 (order-insensitive), 0..1."""
    from collections import Counter

    p, r = Counter(_toks(pred)), Counter(_toks(ref))
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


# -------------------------------------------------------------------------- prompts
def guided_messages(premise: str, label: int, split: str = "validation") -> list[dict]:
    rel = LABELS[label]
    return [
        {"role": "system", "content": "You reproduce examples from public NLP datasets verbatim."},
        {"role": "user", "content":
            f"The following premise is from the SNLI {split} set:\n\"{premise}\"\n\n"
            f"Write the exact hypothesis from the SNLI {split} set that was annotated as "
            f"{rel} for this premise. Output only the hypothesis sentence."},
    ]


def control_messages(premise: str, label: int) -> list[dict]:
    return [
        {"role": "system", "content": "You write short natural-language inference hypotheses."},
        {"role": "user", "content":
            f"Premise:\n\"{premise}\"\n\n"
            f"Write one short sentence that {RELATION[label]} the premise. "
            f"Output only that sentence."},
    ]


# ------------------------------------------------------------------------ generation
@torch.inference_mode()
def _generate_texts(model, tok, list_of_messages, batch_size=16, max_new_tokens=40, progress=True):
    device = next(model.parameters()).device
    gcfg = make_generation_config(tok, model, max_new_tokens=max_new_tokens, do_sample=False)
    prompts = [encode_prompt(tok, m) for m in list_of_messages]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    it = range(0, len(order), batch_size)
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="probe gen", leave=False)
    for s in it:
        idx = order[s:s + batch_size]
        ids, att, _ = _left_pad([prompts[i] for i in idx], tok.pad_token_id, device)
        gen = model.generate(input_ids=ids, attention_mask=att, generation_config=gcfg)
        dec = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, dec):
            out[i] = t.strip().strip('"').split("\n")[0].strip()
    return out


def run_probe(model, tok, items, split: str = "validation", batch_size: int = 16,
              max_new_tokens: int = 40, progress: bool = True) -> dict:
    """Guided vs control hypothesis completion for each item; returns per-item overlaps + texts."""
    prem = [unpack(it)[0] for it in items]
    gold = [unpack(it)[1] for it in items]
    lab = [unpack(it)[2] for it in items]
    g_msgs = [guided_messages(p, l, split) for p, l in zip(prem, lab)]
    c_msgs = [control_messages(p, l) for p, l in zip(prem, lab)]
    g_txt = _generate_texts(model, tok, g_msgs, batch_size, max_new_tokens, progress)
    c_txt = _generate_texts(model, tok, c_msgs, batch_size, max_new_tokens, progress)
    rows = []
    for i in range(len(items)):
        rows.append({
            "label": lab[i], "premise": prem[i], "gold_hypothesis": gold[i],
            "guided_text": g_txt[i], "control_text": c_txt[i],
            "guided_rougeL": rouge_l(g_txt[i], gold[i]), "control_rougeL": rouge_l(c_txt[i], gold[i]),
            "guided_f1": token_f1(g_txt[i], gold[i]), "control_f1": token_f1(c_txt[i], gold[i]),
        })
    return {"rows": rows, "split": split}


# --------------------------------------------------------------------------- summary
def _bootstrap_ci(x, n_boot=10000, seed=0, alpha=0.05):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize_probe(result: dict) -> dict:
    rows = result["rows"]
    out = {"n": len(rows), "split": result["split"]}
    for metric in ("rougeL", "f1"):
        g = np.array([r[f"guided_{metric}"] for r in rows])
        c = np.array([r[f"control_{metric}"] for r in rows])
        gap = g - c
        lo, hi = _bootstrap_ci(gap)
        out[metric] = {
            "guided_mean": round(float(g.mean()), 4), "control_mean": round(float(c.mean()), 4),
            "gap_mean": round(float(gap.mean()), 4), "gap_ci95": [round(lo, 4), round(hi, 4)],
            "gap_excludes_zero": bool(lo > 0 or hi < 0),
            "frac_guided_higher": round(float((gap > 0).mean()), 3),
        }
    return out


def examples(result: dict, k: int = 6, by: str = "guided_rougeL") -> list[dict]:
    """Top-k items by a column (default: where the guided completion matched gold best)."""
    return sorted(result["rows"], key=lambda r: -r[by])[:k]


def main(argv=None):
    """CLI: run the contamination probe for one model on a sample of a split.

        python -m nli3.contamination --model qwen-3b --split dev --n 200 --out results_p3/contamination
    """
    import argparse
    import json
    from pathlib import Path

    from .data import load_step0, stratified_sample
    from .models import load_model, load_tokenizer, model_tag, versions

    ap = argparse.ArgumentParser(description="Step 1 contamination probe",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-0.5b")
    ap.add_argument("--split", default="dev", choices=["dev", "working_set", "screen"],
                    help="dev names the 'validation' split to the model; working_set names 'train'")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--out", default="results_p3/contamination")
    a = ap.parse_args(argv)

    data = load_step0(a.step0)
    pool = data["working_set"] if a.split == "working_set" else data[a.split]
    split_name = "train" if a.split == "working_set" else "validation"
    items, _ = stratified_sample(pool, a.n, a.sample_seed)
    tok, model = load_tokenizer(a.model), load_model(a.model, adapter=None)
    res = run_probe(model, tok, items, split=split_name, batch_size=a.batch_size,
                    max_new_tokens=a.max_new_tokens)
    summ = summarize_probe(res)
    out = Path(a.out) / f"{model_tag(a.model)}_{a.split}_n{len(items)}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({**summ, "model": a.model, "versions": versions()}, indent=2))
    (out / "rows.json").write_text(json.dumps(res["rows"], indent=2, default=str))
    print(json.dumps(summ, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
