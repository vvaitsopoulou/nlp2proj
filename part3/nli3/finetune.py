"""LoRA fine-tuning for NLI (audit items 7, 8, 9).

Item 7: the tutorial's DataCollatorForLanguageModeling put loss on every token, so the
        single answer token was outweighed by ~100 prompt tokens, and the model was also
        trained to generate SNLI premises and hypotheses. Default here: loss on the
        completion only (answer letter + end-of-turn). loss_mask="all" is kept as an
        ablation.
Item 8: seeds reach transformers (TrainingArguments.seed / data_seed) and torch, so LoRA
        init and data order are reproducible.
Item 9: checkpoints are chosen on a held-out slice of the TRAINING fold (early stopping),
        never on the CV validation fold that is later used for evaluation.
        The early-stopping set always uses completion-only labels, so eval_loss is the
        answer cross-entropy and is comparable across loss-mask ablations.

We use transformers.Trainer with our own tokenisation instead of TRL's SFTTrainer: the
label mask is then explicit and does not depend on TRL-version-specific options.

CLI (one fold):
    python -m nli3.finetune --step0 data/step0_data.pkl --cv_seed 0 --fold 0 \
        --model qwen-0.5b --out lora-models
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .models import encode_with_answer, load_tokenizer, model_tag, resolve, versions, _dtype_kwargs
from .prompts import PromptConfig, answer_for_label, build_messages, unpack
from .scoring import option_token_ids

IGNORE = -100


@dataclass
class LoraRunConfig:
    model: str = "qwen-0.5b"
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    lr: float = 2e-4
    epochs: float = 1.0
    batch_size: int = 64
    grad_accum: int = 1
    eval_batch_size: int = 64
    weight_decay: float = 0.0
    warmup_steps: int = 0
    scheduler: str = "linear"
    loss_mask: str = "completion"          # or "all" (tutorial behaviour, ablation only)
    es_frac: float = 0.1                   # held-out slice of the training fold
    eval_steps: int = 100
    patience: int = 3
    max_len: int = 1024
    seed: int = 0
    bf16: bool = True

    def to_dict(self):
        d = asdict(self)
        d["targets"] = list(self.targets)
        return d


# ---------------------------------------------------------------------------- data
def set_all_seeds(seed: int) -> None:
    from transformers import set_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def split_es(items, frac: float, seed: int):
    """Stratified (train, early_stopping) split of a training fold."""
    rng = random.Random(seed)
    by_label = {0: [], 1: [], 2: []}
    for i, it in enumerate(items):
        by_label[unpack(it)[2]].append(i)
    es = set()
    for idx in by_label.values():
        es.update(rng.sample(idx, round(frac * len(idx))))
    return [it for i, it in enumerate(items) if i not in es], [items[i] for i in sorted(es)]


def build_features(tok, items, cfg: PromptConfig, loss_mask: str = "completion",
                   max_len: int = 1024) -> list[dict]:
    """input_ids / labels / attention_mask per item; prompt identical to inference."""
    if loss_mask not in ("completion", "all"):
        raise ValueError("loss_mask must be 'completion' or 'all'")
    feats = []
    for it in items:
        p, h, l = unpack(it)
        prompt, completion = encode_with_answer(tok, build_messages(p, h, cfg),
                                                answer_for_label(l, cfg))
        ids = prompt + completion
        if len(ids) > max_len:
            raise ValueError(f"example of {len(ids)} tokens exceeds max_len={max_len}; "
                             "raise max_len rather than truncating the answer away")
        labels = ([IGNORE] * len(prompt) + completion) if loss_mask == "completion" else list(ids)
        feats.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})
    return feats


class PadCollator:
    """Right-pads a batch; padded label positions are ignored by the loss."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        out = {k: torch.full((len(batch), L), v, dtype=torch.long)
               for k, v in (("input_ids", self.pad_id), ("labels", IGNORE), ("attention_mask", 0))}
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            for k in out:
                out[k][i, :n] = torch.tensor(b[k], dtype=torch.long)
        return out


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, feats):
        self.feats = feats

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, i):
        return self.feats[i]


def _answer_metrics(option_ids):
    """Accuracy on the early-stopping slice from the logits at the answer position."""
    opt = torch.tensor(option_ids)

    def preprocess(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        pos = (labels != IGNORE).int().argmax(-1)                     # first answer token
        rows = torch.arange(labels.shape[0], device=labels.device)
        step = logits[rows, pos - 1][:, opt.to(logits.device)]        # logits at t-1 predict t
        gold_tok = labels[rows, pos]
        gold = (gold_tok[:, None] == opt.to(labels.device)[None]).int().argmax(-1)
        return torch.stack([step.argmax(-1), gold], dim=-1)

    def compute(eval_pred):
        pg = eval_pred.predictions
        pg = pg[0] if isinstance(pg, tuple) else pg
        return {"answer_acc": float((pg[:, 0] == pg[:, 1]).mean())}

    return preprocess, compute


# --------------------------------------------------------------------------- train
def train_lora(train_items, es_items, run: LoraRunConfig, prompt_cfg: PromptConfig,
               out_dir, extra_meta: dict | None = None, use_lora: bool = True) -> dict:
    """Train a LoRA adapter (use_lora=True) or do a full fine-tune of every weight
    (use_lora=False, the small-model reference the plan calls for). Both share the same
    data, prompt, completion-only loss and early-stopping protocol, so the only difference
    is which parameters move -- that is what makes LoRA-vs-full a clean comparison."""
    from transformers import (AutoModelForCausalLM, EarlyStoppingCallback, Trainer,
                              TrainingArguments)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(run.seed)
    cuda = torch.cuda.is_available()
    use_bf16 = run.bf16 and cuda and torch.cuda.is_bf16_supported()

    tok = load_tokenizer(run.model, padding_side="right")
    train_feats = build_features(tok, train_items, prompt_cfg, run.loss_mask, run.max_len)
    es_feats = build_features(tok, es_items, prompt_cfg, "completion", run.max_len)
    opt_ids = option_token_ids(tok, prompt_cfg)

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(resolve(run.model), **_dtype_kwargs(dtype))
    model.config.use_cache = False
    if use_lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=run.r, lora_alpha=run.alpha, lora_dropout=run.dropout,
            target_modules=list(run.targets), bias="none", task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    # Evaluate at least ~twice per epoch, so small training sizes (the 0.5k/2k trajectory
    # points) still get early-stopping checkpoints instead of running with no eval at all.
    steps_per_epoch = max(1, -(-len(train_feats) // (run.batch_size * run.grad_accum)))
    eval_every = max(1, min(run.eval_steps, steps_per_epoch // 2 or 1))

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=run.batch_size,
        per_device_eval_batch_size=run.eval_batch_size,
        gradient_accumulation_steps=run.grad_accum,
        learning_rate=run.lr, num_train_epochs=run.epochs, weight_decay=run.weight_decay,
        lr_scheduler_type=run.scheduler, warmup_steps=run.warmup_steps,
        eval_strategy="steps", eval_steps=eval_every,
        save_strategy="steps", save_steps=eval_every, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=max(1, run.eval_steps // 4), report_to="none",
        bf16=use_bf16, seed=run.seed, data_seed=run.seed,
        remove_unused_columns=False, dataloader_num_workers=0,
    )
    preprocess, compute = _answer_metrics(opt_ids)
    trainer = Trainer(model=model, args=args, train_dataset=_ListDataset(train_feats),
                      eval_dataset=_ListDataset(es_feats), data_collator=PadCollator(tok.pad_token_id),
                      compute_metrics=compute, preprocess_logits_for_metrics=preprocess,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=run.patience)])

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    best = trainer.evaluate()          # best checkpoint is loaded at this point

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    tokens_per_epoch = sum(len(f["input_ids"]) for f in train_feats)
    epochs_done = float(trainer.state.epoch or 0.0)
    meta = {
        "mode": "lora" if use_lora else "full_ft",
        "run_config": run.to_dict(), "prompt_config": prompt_cfg.to_dict(),
        "hf_model": resolve(run.model), "n_train_items": len(train_items), "n_es_items": len(es_items),
        "trainable_params": int(n_train), "total_params": int(n_total),
        "trainable_frac": n_train / n_total,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "wall_seconds": wall, "epochs_done": epochs_done,
        "train_tokens_per_second": tokens_per_epoch * epochs_done / wall if wall > 0 else None,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval": best, "global_steps": trainer.state.global_step,
        "adapter_mb": sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file()) / 1e6,
        "versions": versions(), **(extra_meta or {}),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    return meta


# ------------------------------------------------------------------- linear probe
@torch.inference_mode()
def _mean_pooled_features(model, tok, items, prompt_cfg, batch_size=16, max_len=1024):
    """Masked-mean of the final hidden layer over each prompt (the inference prompt, with
    the generation header, no answer). A frozen-backbone representation to probe."""
    from .models import encode_prompt
    from .scoring import _left_pad

    device = next(model.parameters()).device
    seqs = [encode_prompt(tok, build_messages(*unpack(it)[:2], prompt_cfg)) for it in items]
    seqs = [s[-max_len:] for s in seqs]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))      # length-sort for tight batches
    feats = [None] * len(seqs)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        ids, att, _ = _left_pad([seqs[i] for i in idx], tok.pad_token_id, device)
        hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[-1]
        m = att.unsqueeze(-1).to(hs.dtype)
        pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)              # [b, hidden]
        for j, i in enumerate(idx):
            feats[i] = pooled[j].float().cpu().numpy()
    return np.stack(feats)


def train_linear_probe(train_items, val_items, model_key, prompt_cfg: PromptConfig,
                       out_dir, seed: int = 0, batch_size: int = 16, max_len: int = 1024,
                       extra_meta: dict | None = None) -> dict:
    """Reference: freeze the backbone, mean-pool its last hidden layer, fit multinomial
    logistic regression on the labels. Isolates how linearly separable the frozen
    representation already is -- the floor that LoRA and full fine-tuning must beat."""
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModelForCausalLM

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(seed)
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (cuda and torch.cuda.is_bf16_supported()) else torch.float32
    tok = load_tokenizer(model_key, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(resolve(model_key), **_dtype_kwargs(dtype))
    model = model.to("cuda" if cuda else "cpu").eval()

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    Xtr = _mean_pooled_features(model, tok, train_items, prompt_cfg, batch_size, max_len)
    Xva = _mean_pooled_features(model, tok, val_items, prompt_cfg, batch_size, max_len)
    feat_seconds = time.time() - t0
    ytr = np.array([unpack(it)[2] for it in train_items])
    yva = np.array([unpack(it)[2] for it in val_items])

    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(Xtr, ytr)
    pred = clf.predict(Xva)
    from .evaluate import evaluate
    metrics = evaluate(yva.tolist(), pred.tolist())
    meta = {
        "mode": "linear_probe", "hf_model": resolve(model_key), "feature_dim": int(Xtr.shape[1]),
        "n_train_items": len(train_items), "n_val_items": len(val_items),
        "trainable_params": int(clf.coef_.size + clf.intercept_.size),
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "feat_seconds": feat_seconds, "wall_seconds": feat_seconds,
        "metrics": metrics, "versions": versions(), **(extra_meta or {}),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    from .data import load_step0

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", default="lora-models")
    ap.add_argument("--template", default="definitional")
    ap.add_argument("--n_train", type=int, default=None, help="subsample the fold (learning curve)")
    for f in LoraRunConfig.__dataclass_fields__.values():
        if f.name == "targets":
            ap.add_argument("--targets", nargs="+", default=list(f.default))
        elif f.type in ("bool", bool):
            ap.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(f.type), type(f.default))
            ap.add_argument(f"--{f.name}", type=typ, default=f.default)
    a = ap.parse_args(argv)

    run = LoraRunConfig(**{k: (tuple(v) if k == "targets" else v)
                           for k, v in vars(a).items() if k in LoraRunConfig.__dataclass_fields__})
    data = load_step0(a.step0)
    fold_train = data["cv_sets"][a.cv_seed][a.fold]["training"]
    train, es = split_es(fold_train, run.es_frac, run.seed)
    if len(es) > 1000:                                   # cap the early-stopping eval set: it only
        es = random.Random(run.seed + 1).sample(es, 1000)  # picks checkpoints, and the repeated full-
    if a.n_train:                                        # vocab eval over ~3k items OOMs the 3B models
        train = random.Random(run.seed).sample(train, a.n_train)
    name = (f"{model_tag(run.model)}-s{a.cv_seed}-f{a.fold}-r{run.r}-lr{run.lr:g}"
            f"-{run.loss_mask}-seed{run.seed}" + (f"-n{a.n_train}" if a.n_train else ""))
    meta = train_lora(train, es, run, PromptConfig(template=a.template), Path(a.out) / name,
                      extra_meta={"cv_seed": a.cv_seed, "fold": a.fold,
                                  "data_fingerprints": data["manifest"]["fingerprints"]})
    print(json.dumps({k: meta[k] for k in ("trainable_params", "peak_gpu_mem_gb", "wall_seconds",
                                           "best_eval")}, indent=2, default=str))


if __name__ == "__main__":
    main()
