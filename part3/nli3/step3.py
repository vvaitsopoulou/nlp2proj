"""Step 3: parameter-efficient fine-tuning (LoRA) sweep + references (full FT, linear probe).

One axis at a time. Every config trains on the TRAINING split of one CV fold (seed 0, fold 0
by default) and is evaluated on that fold's held-out VALIDATION split with the locked Step-2
prompt (snli_annotator - letters - scored, zero-shot). Training data is the working-set fold's
own training split, so the validation split is unseen; the early-stopping slice is carved out of
the training split only (finetune.py item 9). Screening lives on one fold -- the chosen config is
then confirmed on all 15 folds (predict.py --split working_set, paired with P1/P2) before Step 4.

Axes:
  trajectory   LoRA at n_train 500 / 2000 / 8000 / full-fold   (the data-scaling curve)
  rank         LoRA r in 4 / 8 / 16 / 32 (alpha = 2r)          at n_train 2000
  targets      attn-qv / attn-qkvo / attn+mlp                  at n_train 2000
  lr           1e-4 / 2e-4 / 5e-4                               at n_train 2000
  epochs       1 / 2 / 3                                        at n_train 2000
  loss_mask    completion / all   (item-7 ablation)            at n_train 2000
  full_ft      full fine-tune at the trajectory sizes          (0.5B reference)
  probe        frozen-backbone linear probe at the sizes       (representation floor)

CLI:
  python -m nli3.step3 --step0 data/step0_data.pkl --model qwen-3b --axis trajectory \
      --cv_seed 0 --fold 0 --out results_p3/step3
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch

from .evaluate import evaluate
from .finetune import LoraRunConfig, split_es, train_linear_probe, train_lora
from .models import load_model, load_tokenizer, model_tag
from .prompts import PromptConfig, unpack
from .scoring import predict_scores

TARGET_SETS = {
    "attn-qv": ("q_proj", "v_proj"),
    "attn-qkvo": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "attn+mlp": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}
TRAJ_SIZES = [500, 2000, 8000, None]          # None = the whole fold-training split (~29k)
SIZE_LABEL = {500: "0.5k", 2000: "2k", 8000: "8k", None: "full"}


@dataclass
class S3:
    label: str
    model: str = "qwen-3b"
    mode: str = "lora"                        # lora | full_ft | probe
    n_train: int | None = 2000
    r: int = 8
    alpha: int = 16
    targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    lr: float = 2e-4
    epochs: float = 1.0
    loss_mask: str = "completion"
    template: str = "snli_annotator"          # the Step-2 lock
    verbalizer: str = "letters"
    option_order: tuple = (0, 1, 2)
    seed: int = 0
    train_batch_size: int = 32
    eval_batch_size: int = 32

    def prompt(self) -> PromptConfig:
        return PromptConfig(self.template, self.verbalizer, tuple(self.option_order), "turns")

    def lora_run(self) -> LoraRunConfig:
        return LoraRunConfig(
            model=self.model, r=self.r, alpha=self.alpha, targets=tuple(self.targets),
            lr=self.lr, epochs=self.epochs, loss_mask=self.loss_mask,
            batch_size=self.train_batch_size, eval_batch_size=self.eval_batch_size, seed=self.seed)

    def to_dict(self) -> dict:
        return {"label": self.label, "model": self.model, "mode": self.mode,
                "n_train": self.n_train, "r": self.r, "alpha": self.alpha,
                "targets": list(self.targets), "lr": self.lr, "epochs": self.epochs,
                "loss_mask": self.loss_mask, "template": self.template,
                "verbalizer": self.verbalizer, "seed": self.seed}


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _evaluate_model(model, tok, val_items, cfg, batch_size) -> dict:
    gold = [unpack(it)[2] for it in val_items]
    pred = predict_scores(model, tok, val_items, cfg, method="first_token",
                          batch_size=batch_size, progress=False)["pred"]
    return evaluate(gold, pred)


def run_config(s3: S3, data: dict, work_dir, cv_seed: int, fold: int) -> dict:
    """Train (or fit) one config, evaluate on the fold's held-out validation split."""
    fold_train = data["cv_sets"][cv_seed][fold]["training"]
    val_items = data["cv_sets"][cv_seed][fold]["validation"]
    train, es = split_es(fold_train, 0.1, s3.seed)
    if len(es) > 1000:                                             # cap the early-stopping eval set:
        es = random.Random(s3.seed + 1).sample(es, 1000)          # it only picks checkpoints, and the
    if s3.n_train and s3.n_train < len(train):                    # repeated full-vocab eval is the memory spike
        train = random.Random(s3.seed).sample(train, s3.n_train)
    actual_n = len(train)
    cfg = s3.prompt()
    extra = {"cv_seed": cv_seed, "fold": fold, "actual_n_train": actual_n}
    t0 = time.time()

    if s3.mode == "probe":
        meta = train_linear_probe(train, val_items, s3.model, cfg, Path(work_dir) / "probe",
                                  seed=s3.seed, batch_size=s3.eval_batch_size, extra_meta=extra)
        m = meta["metrics"]
        row = dict(trainable_params=meta["trainable_params"], trainable_frac=None,
                   wall_seconds=meta["wall_seconds"], peak_gpu_mem_gb=meta["peak_gpu_mem_gb"],
                   adapter_mb=None)
    else:  # lora or full_ft
        use_lora = s3.mode == "lora"
        meta = train_lora(train, es, s3.lora_run(), cfg, work_dir, extra_meta=extra, use_lora=use_lora)
        _free()
        adapter = Path(work_dir) / "adapter"
        if use_lora:
            model = load_model(s3.model, adapter=str(adapter))
        else:
            model = load_model(str(adapter))                       # full-FT weights saved there
        tok = load_tokenizer(s3.model)
        m = _evaluate_model(model, tok, val_items, cfg, s3.eval_batch_size)
        row = dict(trainable_params=meta["trainable_params"], trainable_frac=meta["trainable_frac"],
                   wall_seconds=meta["wall_seconds"], peak_gpu_mem_gb=meta["peak_gpu_mem_gb"],
                   adapter_mb=meta.get("adapter_mb"))
        del model
        _free()

    return {
        **s3.to_dict(), "actual_n_train": actual_n,
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "invalid_rate": m["invalid_rate"],
        "pred_distribution": m["pred_distribution"], "per_class": m["per_class"],
        "total_seconds": time.time() - t0, **row,
    }


# --------------------------------------------------------------------------- axes
def axis(name: str, model: str) -> "OrderedDict[str, S3]":
    def s(label, **kw):
        return S3(label=label, model=model, **kw)

    if name == "trajectory":
        return OrderedDict((SIZE_LABEL[n], s(SIZE_LABEL[n], mode="lora", n_train=n)) for n in TRAJ_SIZES)
    if name == "full_ft":
        return OrderedDict((SIZE_LABEL[n], s(SIZE_LABEL[n], mode="full_ft", n_train=n)) for n in TRAJ_SIZES)
    if name == "probe":
        return OrderedDict((SIZE_LABEL[n], s(SIZE_LABEL[n], mode="probe", n_train=n)) for n in TRAJ_SIZES)
    if name == "rank":
        return OrderedDict((f"r{r}", s(f"r{r}", r=r, alpha=2 * r)) for r in (4, 8, 16, 32))
    if name == "targets":
        return OrderedDict((k, s(k, targets=v)) for k, v in TARGET_SETS.items())
    if name == "lr":
        return OrderedDict((f"lr{lr:g}", s(f"lr{lr:g}", lr=lr)) for lr in (1e-4, 2e-4, 5e-4))
    if name == "epochs":
        return OrderedDict((f"{int(e)}ep", s(f"{int(e)}ep", epochs=float(e))) for e in (1, 2, 3))
    if name == "loss_mask":
        return OrderedDict((lm, s(lm, loss_mask=lm)) for lm in ("completion", "all"))
    raise ValueError(f"unknown axis {name!r}; choose from {AXES}")


AXES = ["trajectory", "rank", "targets", "lr", "epochs", "loss_mask", "full_ft", "probe"]


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    from .data import load_step0

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-3b")
    ap.add_argument("--axis", required=True, choices=AXES)
    ap.add_argument("--cv_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default="results_p3/step3")
    ap.add_argument("--work", default="lora-models/_step3_work", help="scratch dir for adapters")
    ap.add_argument("--batch_size", type=int, default=32, help="train+eval batch (lower for 3B on 32 GB)")
    a = ap.parse_args(argv)

    import shutil

    data = load_step0(a.step0)
    specs = axis(a.axis, a.model)
    for s3 in specs.values():                                      # one knob controls memory
        s3.train_batch_size = s3.eval_batch_size = a.batch_size
    results = []
    for label, s3 in specs.items():
        print(f"=====  {a.model} / {a.axis} / {label}  =====", flush=True)
        work = Path(a.work) / f"{model_tag(a.model)}_{a.axis}_{label}"
        try:
            r = run_config(s3, data, work, a.cv_seed, a.fold)
        except Exception as e:                                     # keep the sweep going
            print(f"!!! {label} failed: {type(e).__name__}: {e}", flush=True)
            continue
        finally:
            shutil.rmtree(work, ignore_errors=True)                # free disk; adapters not reused at screen
        results.append(r)
        extra = f" frac={r['trainable_frac']:.2e}" if r.get("trainable_frac") else ""
        print(f"  {label:10s} acc={r['accuracy']:.4f} f1={r['macro_f1']:.4f} "
              f"n={r['actual_n_train']} wall={r['wall_seconds']:.0f}s{extra}", flush=True)
        _free()

    out = Path(a.out) / f"{model_tag(a.model)}_{a.axis}_s{a.cv_seed}f{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"model": a.model, "axis": a.axis, "cv_seed": a.cv_seed, "fold": a.fold,
         "results": results, "versions": __import__("nli3.models", fromlist=["versions"]).versions()},
        indent=2, default=str))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
