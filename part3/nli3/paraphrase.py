"""Step 6: paraphrase robustness (Q4b) — generation, meaning filter, surface metrics.

We paraphrase the premise and hypothesis SEPARATELY, keep only rewrites that preserve meaning, and
(in step6.py) measure how often each system changes its answer. The meaning check is the crux: a
paraphrase that drops a "not" or makes the hypothesis more specific changes the gold label, so an
"inconsistency" there would be correct behaviour. We therefore filter with an EXTERNAL NLI model
(bidirectional entailment) that is not one of the systems under test.

Two independent paraphrasers (never one of the evaluated LLMs — that would be a confound):
  - back-translation through German (MarianMT) — small, fast, the default.
  - DIPPER (kalpeshk2011/dipper-paraphraser-xxl, 11B) — the tutorial's, heavier; opt-in.

    python -m nli3.paraphrase --step0 data/step0_data.pkl --paraphraser backtranslation \
        --per_class 200 --out results_p3/step6
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch

from .models import versions
from .prompts import unpack


# -------------------------------------------------------------- surface metrics
def token_edit_distance(a: str, b: str) -> int:
    at, bt = a.split(), b.split()
    dp = list(range(len(bt) + 1))
    for i, ca in enumerate(at, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(bt, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
    return dp[-1]


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def sentence_bleu(ref: str, hyp: str, max_n: int = 4) -> float:
    """Simple smoothed sentence BLEU (surface-overlap proxy; lower = more rewording)."""
    rt, ht = ref.split(), hyp.split()
    if not ht:
        return 0.0
    ps = []
    for n in range(1, max_n + 1):
        hng = _ngrams(ht, n)
        if not hng:
            ps.append(1e-9)
            continue
        overlap = sum((hng & _ngrams(rt, n)).values())
        ps.append(max(overlap / sum(hng.values()), 1e-9))
    bp = 1.0 if len(ht) > len(rt) else math.exp(1 - len(rt) / max(1, len(ht)))
    return bp * math.exp(sum(math.log(p) for p in ps) / max_n)


def surface_metrics(orig: str, para: str) -> dict:
    return {"edit_distance": token_edit_distance(orig, para),
            "bleu": round(sentence_bleu(orig, para), 4),
            "is_copy": orig.strip().lower() == para.strip().lower()}


# ------------------------------------------------------------------- generation
def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def backtranslate(texts, fwd="Helsinki-NLP/opus-mt-en-de", bwd="Helsinki-NLP/opus-mt-de-en",
                  batch_size=32, num_beams=5, seed=0) -> list[str]:
    """en -> de -> en pivot paraphrase (MarianMT). Independent of the evaluated LLMs."""
    from transformers import MarianMTModel, MarianTokenizer

    torch.manual_seed(seed)
    dev = _device()

    def translate(src, tok_name, mdl_name):
        tok = MarianTokenizer.from_pretrained(tok_name)
        mdl = MarianMTModel.from_pretrained(mdl_name).to(dev).eval()
        out = []
        for i in range(0, len(src), batch_size):
            batch = src[i:i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            with torch.inference_mode():
                gen = mdl.generate(**enc, num_beams=num_beams, max_length=160)
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        del mdl
        if dev == "cuda":
            torch.cuda.empty_cache()
        return out

    de = translate(texts, fwd, fwd)
    return translate(de, bwd, bwd)


def dipper_paraphrase(texts, lex=40, order=20, batch_size=8, seed=0,
                      model_name="kalpeshk2011/dipper-paraphraser-xxl") -> list[str]:
    """DIPPER (11B T5-XXL). Heavy — opt-in. lex/order diversity per the tutorial (40/20)."""
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    torch.manual_seed(seed)
    dev = _device()
    tok = AutoTokenizer.from_pretrained("google/t5-v1_1-xxl")
    mdl = T5ForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(dev).eval()
    lex_code, order_code = 100 - lex, 100 - order
    out = []
    for i in range(0, len(texts), batch_size):
        prompts = [f"lexical = {lex_code}, order = {order_code} <sent> {t} </sent>"
                   for t in texts[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.inference_mode():
            gen = mdl.generate(**enc, do_sample=True, top_p=0.75, max_length=256)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    del mdl
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


def paraphrase(texts, method, **kw):
    return backtranslate(texts, **kw) if method == "backtranslation" else dipper_paraphrase(texts, **kw)


# ----------------------------------------------------------------- meaning filter
def _entail_probs(mdl, tok, ent_idx, premises, hyps, dev, batch_size):
    probs = []
    for i in range(0, len(premises), batch_size):
        enc = tok(premises[i:i + batch_size], hyps[i:i + batch_size], return_tensors="pt",
                  padding=True, truncation=True, max_length=256).to(dev)
        with torch.inference_mode():
            p = mdl(**enc).logits.softmax(-1)[:, ent_idx]
        probs.extend(p.tolist())
    return probs


def meaning_filter(pairs, model_name="microsoft/deberta-large-mnli", threshold=0.5, batch_size=32) -> list[dict]:
    """Keep a paraphrase only if orig entails para AND para entails orig, by an EXTERNAL NLI model.
    pairs = [(orig, para)]. Returns per-pair {keep, e_fwd, e_bwd} (entailment probs both directions)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev).eval()
    ent_idx = next(i for i, lab in mdl.config.id2label.items() if lab.lower().startswith("entail"))

    origs = [a for a, _ in pairs]
    paras = [b for _, b in pairs]
    e_fwd = _entail_probs(mdl, tok, ent_idx, origs, paras, dev, batch_size)    # orig -> para
    e_bwd = _entail_probs(mdl, tok, ent_idx, paras, origs, dev, batch_size)    # para -> orig
    del mdl
    if dev == "cuda":
        torch.cuda.empty_cache()
    return [{"keep": bool(f >= threshold and b >= threshold), "e_fwd": round(f, 4), "e_bwd": round(b, 4)}
            for f, b in zip(e_fwd, e_bwd)]


# ------------------------------------------------------------------- build the set
def sample_pairs(data, cv_seed=0, fold=0, per_class=200, seed=0) -> list[dict]:
    import random

    val = data["cv_sets"][cv_seed][fold]["validation"]
    by_c = {0: [], 1: [], 2: []}
    for it in val:
        p, h, y = unpack(it)
        by_c[y].append({"premise": p, "hypothesis": h, "label": y})
    rng = random.Random(seed)
    out = []
    for c in (0, 1, 2):
        pool = by_c[c]
        rng.shuffle(pool)
        out.extend(pool[:per_class])
    return out


def build_paraphrase_set(data, method="backtranslation", per_class=200, cv_seed=0, fold=0,
                         filter_model="microsoft/deberta-large-mnli", seed=0) -> dict:
    pairs = sample_pairs(data, cv_seed, fold, per_class, seed)
    prems = [x["premise"] for x in pairs]
    hyps = [x["hypothesis"] for x in pairs]
    p_para = paraphrase(prems, method, seed=seed)
    h_para = paraphrase(hyps, method, seed=seed)
    p_flt = meaning_filter(list(zip(prems, p_para)), filter_model)
    h_flt = meaning_filter(list(zip(hyps, h_para)), filter_model)

    rows = []
    for x, pp, hp, pf, hf in zip(pairs, p_para, h_para, p_flt, h_flt):
        rows.append({**x, "premise_para": pp, "hypothesis_para": hp,
                     "p_keep": pf["keep"], "h_keep": hf["keep"], "p_filter": pf, "h_filter": hf,
                     "p_surface": surface_metrics(x["premise"], pp),
                     "h_surface": surface_metrics(x["hypothesis"], hp)})
    kept_p = sum(r["p_keep"] for r in rows)
    kept_h = sum(r["h_keep"] for r in rows)
    return {"method": method, "n": len(rows), "per_class": per_class,
            "kept_premise": kept_p, "kept_hypothesis": kept_h,
            "copies_premise": sum(r["p_surface"]["is_copy"] for r in rows),
            "copies_hypothesis": sum(r["h_surface"]["is_copy"] for r in rows),
            "rows": rows, "versions": versions()}


def main(argv=None):
    from .data import load_step0

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--paraphraser", default="backtranslation", choices=["backtranslation", "dipper"])
    ap.add_argument("--per_class", type=int, default=200)
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--filter_model", default="microsoft/deberta-large-mnli")
    ap.add_argument("--out", default="results_p3/step6")
    a = ap.parse_args(argv)

    data = load_step0(a.step0)
    t0 = time.time()
    s = build_paraphrase_set(data, a.paraphraser, a.per_class, a.cv_seed, a.fold, a.filter_model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"paraset_{a.paraphraser}.json").write_text(json.dumps(s, indent=2, default=str))
    print(f"{a.paraphraser}: n={s['n']}  premise kept {s['kept_premise']}/{s['n']} "
          f"(copies {s['copies_premise']})  hypothesis kept {s['kept_hypothesis']}/{s['n']} "
          f"(copies {s['copies_hypothesis']})  [{time.time()-t0:.0f}s]  -> {out}")


if __name__ == "__main__":
    main()
