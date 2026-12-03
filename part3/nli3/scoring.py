"""Prediction: option-token scoring and generation (audit items 1, 2, 3).

Item 1: the tutorial's parser read any capital "A" as option A. Scoring compares
        the log-probabilities of the three option tokens instead, so there is
        nothing to parse. For generation, `parse_answer` is strict and returns -1
        for anything it cannot read.
Item 2: no silent retries. An unreadable generation stays -1 and is counted in
        the invalid rate; retrying is a separate, labelled experiment.
Item 3: scoring needs one forward pass and keeps only the last position's logits;
        generation stops after a handful of tokens.
Item 3b (new): Qwen2.5-Instruct's generation_config defaults to sampling with
        top_k=20 and repetition_penalty=1.05. The tutorial's sampling calls inherited
        those silently. Here every generate() call gets an explicit GenerationConfig.
"""
from __future__ import annotations

import inspect
import re
from typing import Sequence

import torch

from .models import encode_prompt, encode_with_answer
from .prompts import (
    LETTERS, VERBALIZERS, PromptConfig, build_messages, label_for_option, option_answers, unpack,
)


# -------------------------------------------------------------------- option tokens
def option_token_ids(tok, cfg: PromptConfig) -> list[int]:
    """Token id the model must emit FIRST for each option, in display order.

    Read off the chat template itself (prompt vs prompt + answer), so tokenizers that
    attach a leading space or merge characters cannot make us score the wrong token.
    """
    msgs = build_messages("A dog runs in a park.", "An animal is outside.", cfg)
    ids = []
    for ans in option_answers(cfg):
        _, completion = encode_with_answer(tok, msgs, ans)
        ids.append(completion[0])
    if len(set(ids)) != 3:
        raise ValueError(
            f"options share a first token {ids} for answers {option_answers(cfg)}; "
            "first-token scoring cannot separate them"
        )
    for ans, i in zip(option_answers(cfg), ids):
        piece = tok.decode([i]).strip()
        if not ans.startswith(piece) or not piece:
            raise ValueError(f"first token of {ans!r} decodes to {piece!r}")
    return ids


def option_answer_tokens(tok, cfg: PromptConfig) -> list[list[int]]:
    """Full answer token ids for each option (display order), for SEQUENCE scoring.

    Read off the chat template and truncated at the first special token, so e.g. the
    word verbalizer scores the complete "entailment" (2 tokens) / "contradiction"
    (3 tokens), not just its first sub-token. The answer comes before the end-of-turn
    token in the completion, so we stop at the first special id.
    """
    msgs = build_messages("A dog runs in a park.", "An animal is outside.", cfg)
    specials = set(tok.all_special_ids)
    out = []
    for ans in option_answers(cfg):
        _, completion = encode_with_answer(tok, msgs, ans)
        toks = []
        for t in completion:
            if t in specials:
                break
            toks.append(t)
        if not toks:
            raise ValueError(f"no non-special answer tokens for {ans!r}")
        out.append(toks)
    if len({tuple(t) for t in out}) != 3:
        raise ValueError(f"two options tokenise identically: {out}")
    return out


def _logits_kwargs(model, n: int = 1) -> dict:
    """Ask the model to compute only the last n positions' logits (saves B x L x 150k
    floats). Returns {} when the model's forward supports neither flag, in which case the
    caller must slice the full-sequence logits itself."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    params = inspect.signature(base.forward).parameters
    if "logits_to_keep" in params:
        return {"logits_to_keep": n}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": n}
    return {}


def _left_pad(seqs: Sequence[Sequence[int]], pad_id: int, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, L - len(s):] = torch.tensor(s, dtype=torch.long)
        att[b, L - len(s):] = 1
    # With left padding, positions must start at 0 on each row's first real token;
    # a plain forward call would otherwise shift every padded row's positions.
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), att.to(device), pos.to(device)


@torch.inference_mode()
def score_encoded(model, prompts: Sequence[Sequence[int]], opt_ids: Sequence[int], pad_id: int):
    """Option log-probs for already-encoded prompts. Returns (logp_options [B,3], mass [B])."""
    device = next(model.parameters()).device
    ids, att, pos = _left_pad(prompts, pad_id, device)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False,
                **_logits_kwargs(model))
    logp = out.logits[:, -1, :].float().log_softmax(-1)
    opt = logp[:, list(opt_ids)]
    mass = opt.exp().sum(-1)                       # prob. mass on the 3 valid answers
    return opt - opt.logsumexp(-1, keepdim=True), mass


@torch.inference_mode()
def score_sequences(model, prompts: Sequence[Sequence[int]], options_tokens: Sequence[Sequence[int]],
                    pad_id: int, length_normalize: bool = True):
    """Full-answer log-prob of each option as a continuation of each prompt.

    For each option (a list of answer-token ids) we run one batched forward pass over
    prompt+answer, gather the model's log-prob of the answer tokens by teacher forcing,
    and sum them (optionally divided by the answer length). Returns normalised option
    log-probs [B, n_options] (log-softmax over the options). One forward pass per option
    (3 total) — still cheap, and it scores multi-token verbalizers correctly, unlike
    first-token scoring.
    """
    device = next(model.parameters()).device
    B, n_opt = len(prompts), len(options_tokens)
    raw = torch.full((B, n_opt), float("-inf"))
    for o, opt in enumerate(options_tokens):
        al = len(opt)
        seqs = [list(p) + list(opt) for p in prompts]
        ids, att, pos = _left_pad(seqs, pad_id, device)
        # Only the last al+1 positions' logits are needed (the predictors of the al answer
        # tokens). Asking the model for just those keeps memory at B x (al+1) x vocab instead
        # of B x L x vocab -- the long-prompt OOM fix. If the model supports neither flag we
        # fall back to slicing the full-sequence logits (identical result, more memory).
        lk = _logits_kwargs(model, al + 1)
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False, **lk).logits
        window = logits if lk else logits[:, -al - 1:, :]
        logp = window[:, :-1, :].float().log_softmax(-1)             # logits at t-1 predict token t
        idx = torch.tensor(opt, device=device).view(1, al, 1).expand(ids.size(0), al, 1)
        g = logp.gather(-1, idx).squeeze(-1).sum(-1)                 # [B] summed answer log-prob
        raw[:, o] = (g / al if length_normalize else g).cpu()
    return raw - raw.logsumexp(-1, keepdim=True)                     # normalise over the options


def predict_scores_messages(model, tok, list_of_messages, cfg: PromptConfig, method: str = "first_token",
                            length_normalize: bool = True, batch_size: int = 16,
                            sort_by_length: bool = True, progress: bool = True) -> dict:
    """Score pre-built chat-message lists (one per item). Supports per-item demos.

    method: "first_token" (fast, 1 forward pass; the Step-1 readout) or "sequence"
            (full-answer length-normalised log-prob; needed for multi-token verbalizers
            such as the label words, and the Step-2 default). For single-token answers
            (letters) the two are equivalent.
    """
    if method == "first_token":
        opt = option_token_ids(tok, cfg)
    elif method == "sequence":
        opt = option_answer_tokens(tok, cfg)
    else:
        raise ValueError(f"method must be 'first_token' or 'sequence', got {method!r}")
    prompts = [encode_prompt(tok, m) for m in list_of_messages]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i])) if sort_by_length \
        else list(range(len(prompts)))
    probs = [None] * len(prompts)
    mass = [None] * len(prompts)
    it = range(0, len(order), batch_size)
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc=f"scoring ({method})", leave=False)
    for s in it:
        idx = order[s:s + batch_size]
        batch = [prompts[i] for i in idx]
        if method == "first_token":
            lp, m = score_encoded(model, batch, opt, tok.pad_token_id)
            m = m.cpu().tolist()
        else:
            lp = score_sequences(model, batch, opt, tok.pad_token_id, length_normalize)
            m = [float("nan")] * len(idx)               # option mass not defined for sequence scoring
        lp = lp.exp().cpu().tolist()
        for j, i in enumerate(idx):
            by_label = [0.0, 0.0, 0.0]
            for opt_pos, pr in enumerate(lp[j]):
                by_label[label_for_option(opt_pos, cfg)] = pr
            probs[i], mass[i] = by_label, m[j]
    preds = [max(range(3), key=lambda k: pr[k]) for pr in probs]
    return {"pred": preds, "probs": probs, "option_mass": mass,
            "n_tokens": [len(p) for p in prompts], "prompt_config": cfg.to_dict(), "method": method}


def predict_scores(model, tok, items, cfg: PromptConfig, demos: Sequence = (),
                   method: str = "first_token", length_normalize: bool = True,
                   batch_size: int = 16, sort_by_length: bool = True, progress: bool = True) -> dict:
    """Zero/few-shot (or LoRA) prediction by option scoring, with demos shared across items.

    Returns lists aligned with `items`: pred (never -1), probs [E,N,C] renormalised over
    options, option_mass (first-token only; NaN for sequence), n_tokens.
    """
    msgs = [build_messages(*unpack(it)[:2], cfg, demos) for it in items]
    return predict_scores_messages(model, tok, msgs, cfg, method, length_normalize,
                                   batch_size, sort_by_length, progress)


# ------------------------------------------------------------------------- parsing
_LETTER = re.compile(r"^(?:(?i:answer)\s*[:\-]?\s*)?([\(\[])?([ABC])([\)\]])?")
_NAMES = ("entailment", "neutral", "contradiction")


def parse_answer(text: str, cfg: PromptConfig, lenient: bool = False) -> int:
    """Strict parser: returns a label id, or -1 if the output cannot be read.

    letters: the answer must open the output, as an uppercase letter that stands alone:
             "B", "(B)", "[B]", "B)", "B.", "B: neutral", "B neutral", "Answer: B".
             "A man is sleeping." and "The answer is B" are NOT read (-> -1).
    names / yesno: the first word must be one of the answer words.
    lenient=True also accepts an output containing exactly one label name anywhere.
    Report lenient numbers separately, never as the main result.
    """
    t = text.strip()
    if cfg.verbalizer == "letters":
        m = _LETTER.match(t)
        if m:
            bracketed = bool(m.group(1) or m.group(3))
            rest = t[m.end():]
            first = rest.strip().split()[0].strip(".,:;!)").lower() if rest.strip() else ""
            if bracketed or rest == "" or rest[0] in ".,:;!" or first in _NAMES:
                return label_for_option(LETTERS.index(m.group(2)), cfg)
    else:
        words = VERBALIZERS[cfg.verbalizer]
        first = re.split(r"[\s\.,:;!]+", t.lower(), maxsplit=1)[0] if t else ""
        if first in words:
            return words.index(first)
    if lenient:
        hits = [i for i, name in enumerate(_NAMES) if re.search(rf"\b{name}\b", t.lower())]
        if len(hits) == 1:
            return hits[0]
    return -1


# ------------------------------------------------------------------------ generation
def make_generation_config(tok, model, max_new_tokens: int = 5, do_sample: bool = False,
                           temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0,
                           num_return_sequences: int = 1):
    """A GenerationConfig built from scratch, so model defaults cannot leak in."""
    from transformers import GenerationConfig

    eos = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id
    kw = dict(max_new_tokens=max_new_tokens, num_beams=1, repetition_penalty=1.0,
              pad_token_id=tok.pad_token_id, eos_token_id=eos,
              num_return_sequences=num_return_sequences, do_sample=do_sample)
    if do_sample:
        kw.update(temperature=temperature, top_p=top_p, top_k=top_k)
    return GenerationConfig(**kw)


@torch.inference_mode()
def generate_answers(model, tok, items, cfg: PromptConfig, demos: Sequence = (),
                     batch_size: int = 16, max_new_tokens: int = 5, do_sample: bool = False,
                     temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0,
                     num_samples: int = 1, seed: int = 0, progress: bool = True) -> dict:
    """Generation-mode prediction (framing B). No retries: unreadable outputs are -1.

    Returns per item: text (list of num_samples strings), pred (list of label ids or -1).
    Results are reproducible for the same seed, batch_size and item order.
    """
    device = next(model.parameters()).device
    gcfg = make_generation_config(tok, model, max_new_tokens, do_sample, temperature, top_p,
                                  top_k, num_samples)
    prompts = []
    for item in items:
        p, h, _ = unpack(item)
        prompts.append(encode_prompt(tok, build_messages(p, h, cfg, demos)))
    texts, preds = [], []
    if do_sample:
        torch.manual_seed(seed)
    it = range(0, len(prompts), batch_size)
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="generating", leave=False)
    for s in it:
        batch = prompts[s:s + batch_size]
        ids, att, _ = _left_pad(batch, tok.pad_token_id, device)
        out = model.generate(input_ids=ids, attention_mask=att, generation_config=gcfg)
        new = out[:, ids.shape[1]:]
        dec = tok.batch_decode(new, skip_special_tokens=True)
        for b in range(len(batch)):
            samples = dec[b * num_samples:(b + 1) * num_samples]
            texts.append(samples)
            preds.append([parse_answer(x, cfg) for x in samples])
    return {"text": texts, "pred": preds, "prompt_config": cfg.to_dict(),
            "decoding": {"do_sample": do_sample, "temperature": temperature, "top_p": top_p,
                         "top_k": top_k, "num_samples": num_samples, "seed": seed,
                         "max_new_tokens": max_new_tokens}}
