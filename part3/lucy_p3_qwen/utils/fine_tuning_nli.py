"""LoRA fine-tuning of a chat LLM for NLI (SNLI), one adapter per CV fold.

- Same prompt as generate_nli.py (nli_prompts.build_messages), so training and
  inference match exactly.
- Plain transformers Trainer (no trl), own collator: no library-version surprises.
- Loss only on the answer (--loss_on answer, default): the model is trained to
  produce the label letter, not to re-predict the instruction and the sentences.
- Saves for each fold: {output_dir}/{model}-fold-{fold}/lora-adapter (+ tokenizer)
  and meta.json with time, peak GPU memory, trainable parameters, loss history.

Evaluate afterwards with:
  python generate_nli.py --model_name qwen-0.5b-instruct-ft-lora --adapter_path {output_dir} ...

Examples:
  # learning curve point: 1000 training examples, fold 0
  python fine_tuning_nli.py --input_path data/snli_cv_seed0.pkl --output_dir lora-nli/n1000 --folds 0 --max_train 1000
  # full run, all folds
  python fine_tuning_nli.py --input_path data/snli_cv_seed0.pkl --output_dir lora-nli/full
"""
import argparse
import json
import math
import os
import pickle
import random
import time

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from nli_prompts import INSTRUCTIONS, LABEL_LETTERS, build_messages, normalize_item

MODEL_IDS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-360m-instruct": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}
TARGETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def encode_example(tokenizer, premise, hypothesis, label, instruction, loss_on, max_length):
    """input_ids + labels for one example; labels are -100 where no loss is wanted."""
    prompt_msgs = build_messages(premise, hypothesis, instruction)
    full_msgs = prompt_msgs + [{"role": "assistant", "content": LABEL_LETTERS[label]}]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template: prompt is not a prefix of the full conversation")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_length:
        return None                                   # too long: skipped (counted in meta)
    labels = list(full_ids)
    if loss_on == "answer":
        labels[:len(prompt_ids)] = [-100] * len(prompt_ids)
    return {"input_ids": full_ids, "labels": labels}


def load_model(mid, dtype):
    # transformers >= 4.56 calls it `dtype`; older versions only know `torch_dtype`
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(mid, **{key: dtype})


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(features):
        n = max(len(f["input_ids"]) for f in features)
        input_ids = torch.full((len(features), n), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(features), n), dtype=torch.long)
        labels = torch.full((len(features), n), -100, dtype=torch.long)
        for i, f in enumerate(features):                     # right padding for training
            L = len(f["input_ids"])
            input_ids[i, :L] = torch.tensor(f["input_ids"])
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(f["labels"])
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODEL_IDS))
    ap.add_argument("--input_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--folds", nargs="*", default=None, help="default: all folds")
    ap.add_argument("--instruction", default="basic", choices=list(INSTRUCTIONS))
    ap.add_argument("--max_train", type=int, default=None, help="random subset of the training fold (learning curve)")
    ap.add_argument("--n_eval", type=int, default=1000, help="validation examples for the eval loss during training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--targets", choices=list(TARGETS), default="attn")
    ap.add_argument("--loss_on", choices=["answer", "all"], default="answer")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_bf16", action="store_true")
    args = ap.parse_args()

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    folds = sets[0] if isinstance(sets, list) else sets
    fold_keys = list(folds) if args.folds is None else [type(next(iter(folds)))(x) for x in args.folds]
    mid = MODEL_IDS[args.model_name]
    use_bf16 = (not args.no_bf16) and args.device == "cuda" and torch.cuda.is_available()
    instruction = INSTRUCTIONS[args.instruction]

    tokenizer = AutoTokenizer.from_pretrained(mid)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    for fold in fold_keys:
        fold_dir = os.path.join(args.output_dir, f"{args.model_name}-fold-{fold}")
        os.makedirs(fold_dir, exist_ok=True)
        rng = random.Random(args.seed)

        train = [normalize_item(x) for x in folds[fold]["training"]]
        if args.max_train and args.max_train < len(train):
            train = rng.sample(train, args.max_train)
        val = [normalize_item(x) for x in folds[fold]["validation"]]
        val = rng.sample(val, min(args.n_eval, len(val)))

        enc = lambda data: [e for e in (encode_example(tokenizer, p, h, l, instruction, args.loss_on, args.max_length)
                                        for p, h, l in data) if e is not None]
        train_enc, val_enc = enc(train), enc(val)
        print(f"fold {fold}: {len(train_enc)} train ({len(train) - len(train_enc)} too long), {len(val_enc)} eval", flush=True)

        # Fresh base model for every fold, so no fold sees another fold's adapter
        model = load_model(mid, torch.bfloat16 if use_bf16 else torch.float32)
        model.config.pad_token_id = tokenizer.pad_token_id
        lora = LoraConfig(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=TARGETS[args.targets], bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.3f}%)", flush=True)

        targs = TrainingArguments(
            output_dir=os.path.join(fold_dir, "trainer_tmp"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.lr,
            lr_scheduler_type="linear",
            warmup_steps=int(0.03 * math.ceil(len(train_enc) / args.batch_size) * args.epochs),
            logging_steps=args.logging_steps,
            eval_strategy="steps",
            eval_steps=max(args.logging_steps, len(train_enc) // args.batch_size // 5 or 1),
            save_strategy="no",
            report_to="none",
            bf16=use_bf16,
            remove_unused_columns=False,
            seed=args.seed,
            use_cpu=args.device == "cpu",
        )
        trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(train_enc),
                          eval_dataset=ListDataset(val_enc), data_collator=make_collator(tokenizer.pad_token_id))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        trainer.train()
        seconds = time.time() - t0

        model.save_pretrained(os.path.join(fold_dir, "lora-adapter"))
        tokenizer.save_pretrained(os.path.join(fold_dir, "lora-adapter"))
        meta = {
            "args": vars(args), "fold": str(fold), "model_id": mid,
            "n_train": len(train_enc), "n_train_skipped_too_long": len(train) - len(train_enc),
            "trainable_params": trainable, "total_params": total,
            "train_seconds": seconds,
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
            "log_history": trainer.state.log_history,
        }
        with open(os.path.join(fold_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"fold {fold} done: {seconds / 60:.1f} min, saved to {fold_dir}/lora-adapter", flush=True)

        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()