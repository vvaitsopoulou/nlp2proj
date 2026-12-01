"""Paraphrasing for NLI (audit item 10).

Tutorial problems fixed here:
* the whole input string was paraphrased -> premise and hypothesis are paraphrased
  separately, so the conditions P'H, PH' and P'H' can all be built (Verma et al. 2023);
* sampling was seeded with random.seed only -> torch is seeded per item, so a rerun
  reproduces the same paraphrases;
* `--do_sample type=bool` made any value, including "False", evaluate to True
  -> a real boolean flag (--do_sample / --no-do_sample);
* a hard-coded NLTK path pointed at the TA's project folder -> standard NLTK lookup;
* items had no id -> every record carries its working-set id (wid) and label.

The meaning check (bidirectional entailment filter, surface-change stats, manual audit)
is Step 6; this module only produces the raw paraphrases.

CLI (on a GPU node with >= ~24 GB for DIPPER in fp16):
    python -m nli3.paraphrase --step0 data/step0_data.pkl --cv_seed 0 --fold 0 \
        --per_class 200 --out data/paraphrases/dipper
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .prompts import unpack


class DipperParaphraser:
    """DIPPER (Krishna et al. 2023), adapted from the authors' reference code on HF."""

    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", verbose=True):
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        from .models import _dtype_kwargs

        t0 = time.time()
        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        self.model = T5ForConditionalGeneration.from_pretrained(
            model, device_map="auto", **_dtype_kwargs(torch.float16))
        self.model.eval()
        if verbose:
            print(f"{model} loaded in {time.time() - t0:.0f}s")

    @torch.inference_mode()
    def __call__(self, text: str, lex_diversity: int = 40, order_diversity: int = 20,
                 **gen_kwargs) -> str:
        assert lex_diversity in (0, 20, 40, 60, 80, 100)
        assert order_diversity in (0, 20, 40, 60, 80, 100)
        # SNLI sentences are single sentences: one window, no prefix context. Passing the
        # premise as context when paraphrasing the hypothesis could leak premise content.
        src = f"lexical = {100 - lex_diversity}, order = {100 - order_diversity} <sent> {' '.join(text.split())} </sent>"
        enc = self.tokenizer([src], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**enc, **gen_kwargs)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()


def sample_for_paraphrase(working_set, fold_of_seed, fold: int, per_class: int, seed: int):
    """Stratified sample of one validation fold, returned with working-set ids."""
    rng = random.Random(seed)
    by_label = {0: [], 1: [], 2: []}
    for wid, it in enumerate(working_set):
        if int(fold_of_seed[wid]) == fold:
            by_label[unpack(it)[2]].append(wid)
    return sorted(w for l in (0, 1, 2) for w in rng.sample(by_label[l], per_class))


def paraphrase_items(paraphrase_fn, working_set, wids, seed: int = 42, sides=("premise", "hypothesis"),
                     checkpoint_path=None, **kwargs) -> list[dict]:
    """Paraphrase each side of each selected item separately (seeded per item and side)."""
    done = {}
    if checkpoint_path and Path(checkpoint_path).exists():
        done = {r["wid"]: r for r in json.loads(Path(checkpoint_path).read_text())}
    records = []
    for n, wid in enumerate(wids):
        if wid in done:
            records.append(done[wid])
            continue
        p, h, l = unpack(working_set[wid])
        rec = {"wid": int(wid), "label": l, "premise": p, "hypothesis": h}
        for k, side in enumerate(sides):
            torch.manual_seed(seed * 1_000_003 + wid * 2 + k)
            rec[f"{side}_para"] = paraphrase_fn(rec[side], **kwargs)
        records.append(rec)
        if checkpoint_path and (n + 1) % 50 == 0:
            Path(checkpoint_path).write_text(json.dumps(records, ensure_ascii=False))
    if checkpoint_path:
        Path(checkpoint_path).write_text(json.dumps(records, ensure_ascii=False))
    return records


def conditions(rec: dict) -> dict:
    """The four versions of one item, as ((premise, hypothesis), label)."""
    p, h, pp, hp, l = rec["premise"], rec["hypothesis"], rec["premise_para"], rec["hypothesis_para"], rec["label"]
    return {"PH": ((p, h), l), "P'H": ((pp, h), l), "PH'": ((p, hp), l), "P'H'": ((pp, hp), l)}


def main(argv=None):
    from .data import load_step0

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--per_class", type=int, default=200)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lex_diversity", type=int, default=40)
    ap.add_argument("--order_diversity", type=int, default=20)
    ap.add_argument("--top_p", type=float, default=0.75)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default="data/paraphrases/dipper")
    a = ap.parse_args(argv)

    data = load_step0(a.step0)
    wids = sample_for_paraphrase(data["working_set"], data["fold_of"][a.cv_seed], a.fold,
                                 a.per_class, a.sample_seed)
    out = Path(a.out) / f"s{a.cv_seed}-f{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(a).items()}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    dp = DipperParaphraser()
    recs = paraphrase_items(dp, data["working_set"], wids, seed=a.seed,
                            checkpoint_path=out / "paraphrases.json",
                            lex_diversity=a.lex_diversity, order_diversity=a.order_diversity,
                            do_sample=a.do_sample, top_p=a.top_p, top_k=None,
                            max_length=a.max_length)
    print(f"wrote {len(recs)} records to {out / 'paraphrases.json'}")


if __name__ == "__main__":
    main()
