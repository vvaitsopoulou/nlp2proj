"""Prediction runner: the replacement for the tutorial's generate.py.

Writes one JSON line per item (with its id), a metrics file and the rendered prompt of
the first item, so every number can be traced back to the exact model input.

    # zero-shot scoring of the whole 40k working set (gives all 15 fold vectors)
    python -m nli3.predict --model qwen-0.5b --split working_set --out predictions

    # few-shot, 6 demos (2 per class), shuffled with seed 1
    python -m nli3.predict --model qwen-3b --split screen --shots_per_class 2 --demo_seed 1

    # LoRA adapter on its own CV validation fold
    python -m nli3.predict --model qwen-0.5b --adapter lora-models/<run>/adapter \
        --split fold --cv_seed 0 --fold 0

    # generation mode (framing B), greedy
    python -m nli3.predict --model qwen-0.5b --split screen --mode generate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .evaluate import evaluate, fold_accuracies
from .fewshot import as_tuples, sample_demos, save_demos
from .models import load_model, load_tokenizer, model_tag, save_rendered, versions
from .prompts import PromptConfig, build_messages, unpack
from .scoring import generate_answers, predict_scores


def select_split(data, split, cv_seed=0, fold=0):
    """Returns (items, ids). ids are wids for the working set, dev indices for dev/screen."""
    if split == "working_set":
        return data["working_set"], list(range(len(data["working_set"])))
    if split == "fold":
        f = data["fold_of"][cv_seed]
        wids = [w for w in range(len(f)) if f[w] == fold]
        return [data["working_set"][w] for w in wids], wids
    if split == "screen":
        return data["screen"], data["screen_dev_idx"]
    if split in ("dev", "test"):
        return data[split], list(range(len(data[split])))
    raise ValueError(split)


def main(argv=None):
    from .data import load_step0

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-0.5b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="screen", choices=["working_set", "fold", "screen", "dev", "test"])
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--mode", default="score", choices=["score", "generate"])
    ap.add_argument("--template", default="definitional")
    ap.add_argument("--verbalizer", default="letters")
    ap.add_argument("--option_order", default="012")
    ap.add_argument("--demo_placement", default="turns", choices=["turns", "system"])
    ap.add_argument("--shots_per_class", type=int, default=0)
    ap.add_argument("--demo_seed", type=int, default=0)
    ap.add_argument("--demo_order", default="shuffle", choices=["shuffle", "interleaved", "blocked"])
    ap.add_argument("--demo_labels", default="gold", choices=["gold", "random", "flipped"])
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=False,
                    help="contextual calibration (Zhao 2021); the locked Qwen config uses it")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--gen_seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke runs)")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow_test", action="store_true")
    a = ap.parse_args(argv)

    if a.split == "test" and not a.allow_test:
        raise SystemExit("test is used once, at the end (Step 9). Pass --allow_test to run on it.")
    data = load_step0(a.step0)
    items, ids = select_split(data, a.split, a.cv_seed, a.fold)
    if a.limit:
        items, ids = items[: a.limit], ids[: a.limit]
    cfg = PromptConfig(template=a.template, verbalizer=a.verbalizer,
                       option_order=tuple(int(c) for c in a.option_order),
                       demo_placement=a.demo_placement)
    demos = []
    if a.shots_per_class:
        demos = sample_demos(data["demo_pool"], a.shots_per_class, a.demo_seed,
                             order=a.demo_order, label_mode=a.demo_labels)
    tag = a.tag or "_".join(x for x in [
        model_tag(a.model) + ("-lora" if a.adapter else ""), a.split if a.split != "fold" else f"s{a.cv_seed}f{a.fold}",
        a.mode, cfg.key, f"k{a.shots_per_class}" + (f"-d{a.demo_seed}{a.demo_order[0]}{a.demo_labels[0]}"
                                                    if a.shots_per_class else ""),
        ("cal" if a.calibrate else None),
        (f"T{a.temperature:g}p{a.top_p:g}n{a.num_samples}" if a.do_sample else None)] if x)
    out = Path(a.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    if demos:
        save_demos(demos, out / "demos.json", seed=a.demo_seed, order=a.demo_order,
                   label_mode=a.demo_labels, n_per_class=a.shots_per_class)

    tok = load_tokenizer(a.model)
    model = load_model(a.model, adapter=a.adapter)
    p0, h0, _ = unpack(items[0])
    save_rendered(tok, build_messages(p0, h0, cfg, as_tuples(demos)), out / "rendered_prompt.json")

    t0 = time.time()
    p_cf = None
    if a.mode == "score":
        res = predict_scores(model, tok, items, cfg, as_tuples(demos), batch_size=a.batch_size)
        preds = res["pred"]
        if a.calibrate:                                 # Zhao 2021: cancel the content-free label bias
            from .calibrate import apply_calibration, content_free_probs
            p_cf = content_free_probs(model, tok, cfg, method="first_token", demos=as_tuples(demos))
            cal, preds = apply_calibration(res["probs"], p_cf)
            res["probs"] = cal.tolist()
            p_cf = p_cf.tolist()
    else:
        res = generate_answers(model, tok, items, cfg, as_tuples(demos), batch_size=a.batch_size,
                               do_sample=a.do_sample, temperature=a.temperature, top_p=a.top_p,
                               num_samples=a.num_samples, seed=a.gen_seed)
        preds = [p[0] for p in res["pred"]]            # first sample is the headline prediction
    seconds = time.time() - t0

    golds = [unpack(it)[2] for it in items]
    with open(out / "predictions.jsonl", "w") as f:
        for j, (i, it) in enumerate(zip(ids, items)):
            p, h, l = unpack(it)
            rec = {"id": int(i), "label": l, "pred": preds[j]}
            if a.mode == "score":
                rec.update(probs=res["probs"][j], option_mass=res["option_mass"][j])
            else:
                rec.update(text=res["text"][j], preds=res["pred"][j])
            f.write(json.dumps(rec) + "\n")
    metrics = evaluate(golds, preds)
    if a.split == "working_set" and not a.limit:
        correct = [int(p == g) for p, g in zip(preds, golds)]
        metrics["fold_accuracies"] = fold_accuracies(correct, data["fold_of"])
    metrics.update(seconds=seconds, items_per_second=len(items) / seconds, args=vars(a),
                   prompt_config=cfg.to_dict(), versions=versions(), content_free_probs=p_cf,
                   data_fingerprints=data["manifest"]["fingerprints"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"{tag}: acc={metrics['accuracy']:.4f} invalid={metrics['invalid_rate']:.4f} "
          f"({len(items) / seconds:.1f} items/s) -> {out}")


if __name__ == "__main__":
    main()
