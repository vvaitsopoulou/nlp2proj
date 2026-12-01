"""Step 0 checks: one function per audit item, each returning a dict with `ok`.

Run them from the notebook (see project3_step0.ipynb). Model-free checks run anywhere;
model checks run on CPU for Qwen-0.5B with a handful of items, or on a GPU node.
"""
from __future__ import annotations


import torch

from .evaluate import evaluate
from .fewshot import as_tuples, sample_demos
from .finetune import IGNORE, build_features
from .models import CHAT_KWARGS, encode_prompt, render
from .prompts import ALL_OPTION_ORDERS, PromptConfig, build_messages, unpack
from .scoring import (generate_answers, make_generation_config, option_token_ids, parse_answer,
                      predict_scores)


def _report(name: str, ok, **info) -> dict:
    """ok: True (PASS), False (FAIL) or None (INCONCLUSIVE: the check had nothing to test)."""
    print(f"[{ {True: 'PASS', False: 'FAIL', None: 'INCONCLUSIVE'}[ok] }] {name}")
    for k, v in info.items():
        print(f"        {k}: {v}")
    return {"check": name, "ok": ok if ok is None else bool(ok), **info}


# ------------------------------------------------------------------ item 1: parsing
PARSER_CASES = [
    ("B", 1), (" (C) contradiction", 2), ("A.", 0), ("Answer: B", 1), ("[A]", 0),
    ("B neutral", 1), ("A: entailment", 0), ("C\n", 2),
    ("A man is playing a guitar.", -1), ("The answer is B", -1), ("Answer:", -1),
    ("b", -1), ("", -1), ("Neutral", -1), ("ABC", -1),
]


def check_parser() -> dict:
    cfg = PromptConfig()
    bad = [(t, exp, parse_answer(t, cfg)) for t, exp in PARSER_CASES if parse_answer(t, cfg) != exp]
    # the tutorial's parser, for contrast
    old = lambda s: 0 if "A" in s else 1 if "B" in s else 2 if "C" in s else 3 if "D" in s else -1
    old_wrong = [t for t, exp in PARSER_CASES if old(t) != exp]
    perm = PromptConfig(option_order=(2, 0, 1))          # A = contradiction, B = entailment
    perm_ok = parse_answer("A", perm) == 2 and parse_answer("C", perm) == 1
    return _report("item 1: strict parser", not bad and perm_ok, failures=bad,
                   tutorial_parser_wrong_on=old_wrong, permuted_options_ok=perm_ok)


# ------------------------------------------------------------- items 5/6/12: prompts
def check_prompt(tok, cfg: PromptConfig = PromptConfig()) -> dict:
    item = (("A man is playing a guitar on stage.", "A man is performing music."), 0)
    p, h, l = unpack(item)
    msgs = build_messages(p, h, cfg)
    text = render(tok, msgs, add_generation_prompt=True)
    feats = build_features(tok, [item], cfg, "completion")[0]
    target = tok.decode([t for t in feats["labels"] if t != IGNORE])
    dated = ("Today Date" in text) or ("Cutting Knowledge" in text)
    date_ok = (not dated) or (CHAT_KWARGS["date_string"] in text)
    return _report(f"items 5/6/12: prompt for {getattr(tok, 'name_or_path', '?')}",
                   date_ok and target.strip().startswith("A"),
                   n_prompt_tokens=len(encode_prompt(tok, msgs)),
                   template_adds_date=dated, date_pinned=date_ok,
                   training_target=repr(target), rendered_prompt="\n" + text)


def check_option_tokens(tok) -> dict:
    out, ok = {}, True
    for verb in ("letters", "names", "yesno"):
        try:
            ids = option_token_ids(tok, PromptConfig(verbalizer=verb))
            out[verb] = [f"{tok.decode([i])!r}={i}" for i in ids]
        except ValueError as e:
            out[verb] = f"NOT first-token separable: {e}"
            ok = ok and verb != "letters"
    perm_ok = all(len(set(option_token_ids(tok, PromptConfig(option_order=o)))) == 3
                  for o in ALL_OPTION_ORDERS)
    return _report("item 1/3: option tokens", ok and perm_ok, all_6_orders_ok=perm_ok, **out)


# ----------------------------------------------------- items 1/2/3: model behaviour
def check_batched_vs_single(model, tok, items, cfg: PromptConfig = PromptConfig(), tol=None) -> dict:
    dtype = next(model.parameters()).dtype
    tol = tol if tol is not None else (2e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4)
    batched = predict_scores(model, tok, items, cfg, batch_size=len(items), progress=False)
    single = predict_scores(model, tok, items, cfg, batch_size=1, progress=False)
    diff = max(abs(a - b) for pa, pb in zip(batched["probs"], single["probs"]) for a, b in zip(pa, pb))
    same = sum(a == b for a, b in zip(batched["pred"], single["pred"])) / len(items)
    return _report("items 1/3: batched scoring == one-by-one", diff <= tol,
                   max_prob_diff=f"{diff:.2e} (tol {tol:g}, dtype {dtype})", same_pred_rate=same)


def check_score_vs_greedy(model, tok, items, cfg: PromptConfig = PromptConfig()) -> dict:
    """Wherever greedy decoding's FIRST token is an option token, scoring must agree."""
    sc = predict_scores(model, tok, items, cfg, batch_size=8, progress=False)
    gen = generate_answers(model, tok, items, cfg, batch_size=8, max_new_tokens=5, progress=False)
    opt = option_token_ids(tok, cfg)
    first_tok_is_option, agree = 0, 0
    for i, it in enumerate(items):
        p, h, _ = unpack(it)
        ids = torch.tensor([encode_prompt(tok, build_messages(p, h, cfg))])
        with torch.inference_mode():
            nxt = model(input_ids=ids.to(model.device)).logits[0, -1].argmax().item()
        if nxt in opt:
            first_tok_is_option += 1
            agree += int(sc["pred"][i] == cfg.option_order[opt.index(nxt)])
    gen_preds = [g[0] for g in gen["pred"]]
    invalid = sum(g == -1 for g in gen_preds) / len(items)
    examples = [t[0] for t in gen["text"][:5]]
    ok = None if first_tok_is_option == 0 else agree == first_tok_is_option
    return _report("items 1/2/3: scoring agrees with greedy where greedy starts with an option", ok,
                   greedy_first_token_is_option=f"{first_tok_is_option}/{len(items)}",
                   agreement=f"{agree}/{first_tok_is_option}",
                   generation_invalid_rate=invalid, mean_option_mass=sum(sc["option_mass"]) / len(items),
                   first_generations=examples)


def check_generation_defaults(model, tok) -> dict:
    keys = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")
    shipped = getattr(model, "nli3_original_generation_config", None)
    now = {k: getattr(model.generation_config, k, None) for k in keys}
    ours = make_generation_config(tok, model, do_sample=True, temperature=0.7, top_p=1.0)
    explicit = {k: getattr(ours, k, None) for k in keys}
    neutral = (now["do_sample"] in (False, None) and now["repetition_penalty"] in (1.0, None)
               and now["top_k"] in (50, 0, None) and now["top_p"] in (1.0, None))
    ok = shipped is not None and neutral and explicit["repetition_penalty"] == 1.0 \
        and explicit["top_k"] in (0, None)
    return _report("item 3b: model generation defaults are not inherited", ok,
                   shipped_defaults=shipped, after_load_model=now, our_sampling_config=explicit)


# ------------------------------------------------------------------- item 4: demos
def check_demos(demo_pool, working_set, n_per_class=2) -> dict:
    ws = {(unpack(i)[0], unpack(i)[1]) for i in working_set}
    a = sample_demos(demo_pool, n_per_class, seed=1)
    b = sample_demos(demo_pool, n_per_class, seed=1)
    c = sample_demos(demo_pool, n_per_class, seed=2)
    blocked = sample_demos(demo_pool, n_per_class, seed=1, order="blocked")
    rnd = sample_demos(demo_pool, 50, seed=1, label_mode="random")
    counts = {l: sum(d["label"] == l for d in a) for l in (0, 1, 2)}
    overlap = sum((d["premise"], d["hypothesis"]) in ws for d in a + c)
    cfg = PromptConfig()
    turns = build_messages("p", "h", cfg, as_tuples(a))
    ok = (all(v == n_per_class for v in counts.values()) and a == b and a != c and overlap == 0
          and [d["label"] for d in blocked] == sorted(d["label"] for d in blocked)
          and len(turns) == 2 + 2 * len(a)
          and 0.15 < sum(d["shown_label"] != d["label"] for d in rnd) / len(rnd) < 0.9)
    return _report("item 4: few-shot demos", ok, per_class=counts, same_seed_same_demos=a == b,
                   new_seed_new_demos=a != c, overlap_with_working_set=overlap,
                   label_order_shuffled=[d["label"] for d in a], chat_messages=len(turns))


# ------------------------------------------------------------------ item 7: loss mask
def check_loss_mask(tok, cfg: PromptConfig = PromptConfig()) -> dict:
    items = [(("A woman reads a book.", "A woman is sleeping."), 2),
             (("Kids play soccer.", "Children are outside."), 0)]
    comp = build_features(tok, items, cfg, "completion")
    allm = build_features(tok, items, cfg, "all")
    n_comp = [sum(t != IGNORE for t in f["labels"]) for f in comp]
    n_all = [sum(t != IGNORE for t in f["labels"]) for f in allm]
    targets = [tok.decode([t for t in f["labels"] if t != IGNORE]) for f in comp]
    prompt_ok = all(f["input_ids"][: len(f["input_ids"]) - n] == encode_prompt(
        tok, build_messages(*unpack(it)[:2], cfg)) for f, n, it in zip(comp, n_comp, items))
    ok = prompt_ok and all(n <= 4 for n in n_comp) and targets[0].strip().startswith("C")
    return _report("item 7: loss on the answer only", ok,
                   loss_tokens_completion=n_comp, loss_tokens_tutorial_style=n_all,
                   completion_targets=[repr(t) for t in targets],
                   train_prompt_equals_inference_prompt=prompt_ok)


# ---------------------------------------------------------------- item 13: metrics
def check_eval() -> dict:
    gold = [0, 1, 2, 0, 1, 2, 0, 1]
    pred = [0, 1, -1, 0, -1, 2, 1, 1]
    m = evaluate(gold, pred)
    ok = abs(m["accuracy"] - 5 / 8) < 1e-9 and abs(m["invalid_rate"] - 2 / 8) < 1e-9 \
        and abs(m["accuracy_on_valid"] - 5 / 6) < 1e-9 and m["confusion"][2][3] == 1
    return _report("item 13: invalid outputs reported, never a class", ok,
                   accuracy=m["accuracy"], invalid_rate=m["invalid_rate"],
                   accuracy_on_valid=round(m["accuracy_on_valid"], 4), macro_f1=round(m["macro_f1"], 4),
                   confusion_rows_gold_cols_pred_plus_invalid=m["confusion"])


def summary(results: list[dict]) -> None:
    n_ok = sum(r["ok"] is True for r in results)
    n_inc = sum(r["ok"] is None for r in results)
    print(f"\n{n_ok}/{len(results)} checks passed" + (f", {n_inc} inconclusive" if n_inc else ""))
    for r in results:
        if r["ok"] is False:
            print("  FAILED:", r["check"])
        elif r["ok"] is None:
            print("  INCONCLUSIVE:", r["check"])
