"""NLI predictions with chat LLMs: 0-/few-shot prompting and LoRA fine-tuned models.

Two methods:
  --method score     (default) one forward pass, compare the next-token probabilities of
                     "A", "B", "C". No invalid outputs, gives a probability per label, fast.
  --method generate  let the model write an answer (greedy, or sampling with --temperature)
                     and parse it. Needed for the sampling-parameter experiments.

Output: one JSON per fold, {output_path}/{model_name}_{tag}_{fold}.json, readable by
eval_analysis_utils.evaluate_predictions(output_path, model_name, tag).
Run settings, demonstrations and timing go to {output_path}/meta/.

Example (0-shot, cheap ablation on 2000 examples of fold 0):
  python generate_nli.py --input_path data/snli_cv.pkl --output_path predictions \
      --folds 0 --max_examples 2000 --instruction definitions
"""
import argparse
import json
import os
import pickle
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nli_prompts import (INSTRUCTIONS, LABEL_LETTERS, build_messages,
                         normalize_item, parse_answer)

MODEL_IDS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm2-360m-instruct": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",   # gated: needs HF login
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",   # gated: needs HF login
}
FT_SUFFIX = "-ft-lora"


class NLIModel:
    def __init__(self, model_name, device="cuda", use_bf16=True, adapter_dir=None):
        base_name = model_name[: -len(FT_SUFFIX)] if model_name.endswith(FT_SUFFIX) else model_name
        if base_name not in MODEL_IDS:
            raise ValueError(f"Unknown model {model_name}. Options: {list(MODEL_IDS)} (+ '{FT_SUFFIX}')")
        mid = MODEL_IDS[base_name]
        self.device = device

        kwargs = {}
        if use_bf16 and device == "cuda" and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16   # newer transformers warn and prefer `dtype`; both work

        model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
        if model_name.endswith(FT_SUFFIX):
            from peft import PeftModel
            if adapter_dir is None or not os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
                raise FileNotFoundError(f"No LoRA adapter at {adapter_dir}")
            model = PeftModel.from_pretrained(model, adapter_dir)
            self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(mid)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"   # prompts must end where the answer starts
        self.model = model.to(device).eval()

        # Token ids of the answer letters; each must be a single token
        self.letter_ids = []
        for letter in LABEL_LETTERS:
            ids = self.tokenizer.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"'{letter}' is not a single token for {mid}: {ids}")
            self.letter_ids.append(ids[0])

    def _encode(self, batch_messages):
        # Render to text first (avoids version differences in tokenize=True), then tokenize.
        # The chat template already contains the special tokens, so add_special_tokens=False.
        texts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in batch_messages]
        enc = self.tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    @torch.inference_mode()
    def score(self, batch_messages):
        """Probabilities of A/B/C as the first answer token.

        Returns (probs, letter_mass): probs renormalised over A/B/C (rows sum to 1);
        letter_mass = share of the full next-token distribution that falls on A/B/C
        (low values mean the model would rather say something else).
        """
        enc = self._encode(batch_messages)
        # With left padding, position ids must start at 0 at the first real token
        position_ids = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = self.model(**enc, position_ids=position_ids).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)[:, self.letter_ids]
        letter_mass = logp.exp().sum(-1)
        probs = torch.softmax(logp, dim=-1)
        return probs.cpu().tolist(), letter_mass.cpu().tolist()

    @torch.inference_mode()
    def generate(self, batch_messages, temperature=0.0, top_p=1.0, max_new_tokens=10):
        enc = self._encode(batch_messages)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        out = self.model.generate(**enc, **gen_kwargs)
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def load_folds(path):
    with open(path, "rb") as f:
        sets = pickle.load(f)
    # layout: [ {fold: {"training": [...], "validation": [...]}} ]  (or the dict itself)
    return sets[0] if isinstance(sets, list) else sets


def pick_demos(training, k_per_class, order, seed):
    """k examples per class from the training set; fixed (A,B,C,A,B,C...) or shuffled order."""
    if k_per_class == 0:
        return []
    rng = random.Random(seed)
    items = [normalize_item(x) for x in training]
    by_class = {c: [x for x in items if x[2] == c] for c in range(len(LABEL_LETTERS))}
    chosen = {c: rng.sample(by_class[c], k_per_class) for c in by_class}
    demos = [chosen[c][i] for i in range(k_per_class) for c in sorted(chosen)]
    if order == "shuffled":
        rng.shuffle(demos)
    return demos


def make_tag(args):
    tag = f"{args.method}-{args.instruction}-k{args.k_per_class}"
    if args.k_per_class > 0:
        tag += f"-{args.demo_order}-d{args.demo_seed}"
    if args.method == "generate":
        tag += f"-t{args.temperature}" + (f"-p{args.top_p}" if args.top_p < 1 else "")
    if args.max_examples:
        tag += f"-n{args.max_examples}"
    return tag.replace("_", "-")   # underscores would break the file-name parsing in eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwen-0.5b-instruct")
    ap.add_argument("--adapter_path", default=None,
                    help="parent folder of the LoRA runs, e.g. .../lora-models (for *-ft-lora models)")
    ap.add_argument("--input_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--folds", nargs="*", default=None, help="default: all folds in the pickle")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--method", choices=["score", "generate"], default="score")
    ap.add_argument("--instruction", choices=list(INSTRUCTIONS), default="basic")
    ap.add_argument("--k_per_class", type=int, default=0, help="few-shot demonstrations per class")
    ap.add_argument("--demo_order", choices=["fixed", "shuffled"], default="fixed")
    ap.add_argument("--demo_seed", type=int, default=0)
    ap.add_argument("--max_examples", type=int, default=None, help="random subset per fold (cheap ablations)")
    ap.add_argument("--subset_seed", type=int, default=0, help="keep fixed so all ablations use the same subset")
    ap.add_argument("--temperature", type=float, default=0.0, help="generate only; 0 = greedy")
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=10)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--tag", default=None, help="override the automatic run name")
    args = ap.parse_args()

    folds = load_folds(args.input_path)
    fold_keys = list(folds) if args.folds is None else [type(next(iter(folds)))(f) for f in args.folds]
    tag = args.tag or make_tag(args)
    instruction = INSTRUCTIONS[args.instruction]
    os.makedirs(os.path.join(args.output_path, "meta"), exist_ok=True)
    torch.manual_seed(args.sample_seed)

    base_name = args.model_name[: -len(FT_SUFFIX)] if args.model_name.endswith(FT_SUFFIX) else args.model_name
    model = None
    for fold in fold_keys:
        # Fine-tuned: one adapter per fold. Base model: load once.
        if model is None or args.model_name.endswith(FT_SUFFIX):
            adapter_dir = None
            if args.model_name.endswith(FT_SUFFIX):
                if args.adapter_path is None:
                    raise ValueError("--adapter_path is required for fine-tuned models")
                adapter_dir = os.path.join(args.adapter_path, f"{base_name}-fold-{fold}", "lora-adapter")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = NLIModel(args.model_name, args.device, not args.no_bf16, adapter_dir)

        data = [normalize_item(x) for x in folds[fold][args.split]]
        idx = list(range(len(data)))
        if args.max_examples and args.max_examples < len(data):
            idx = sorted(random.Random(args.subset_seed).sample(idx, args.max_examples))
        demos = pick_demos(folds[fold]["training"], args.k_per_class, args.demo_order, args.demo_seed)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        results = {}
        for start in range(0, len(idx), args.batch_size):
            batch_idx = idx[start:start + args.batch_size]
            msgs = [build_messages(data[i][0], data[i][1], instruction, demos) for i in batch_idx]
            if args.method == "score":
                probs, mass = model.score(msgs)
                for i, p, m in zip(batch_idx, probs, mass):
                    results[i] = {"predicted_label": int(max(range(3), key=p.__getitem__)),
                                  "probs": p, "letter_mass": m}
            else:
                texts = model.generate(msgs, args.temperature, args.top_p, args.max_new_tokens)
                for i, t in zip(batch_idx, texts):
                    results[i] = {"predicted_label": parse_answer(t), "generated_string": t}
            if (start // args.batch_size) % 20 == 0:
                print(f"fold {fold}: {start + len(batch_idx)}/{len(idx)}", flush=True)
        seconds = time.time() - t0

        out = {}
        for i in idx:
            p, h, label = data[i]
            out[str(i)] = {"premise": p, "hypothesis": h, "label": label, **results[i]}
        with open(os.path.join(args.output_path, f"{args.model_name}_{tag}_{fold}.json"), "w") as f:
            json.dump(out, f, indent=1)

        meta = {
            "args": vars(args), "tag": tag, "fold": str(fold), "instruction_text": instruction,
            "demos": demos, "n_examples": len(idx), "seconds": seconds,
            "examples_per_second": len(idx) / seconds if seconds else None,
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        }
        with open(os.path.join(args.output_path, "meta", f"{args.model_name}_{tag}_{fold}.json"), "w") as f:
            json.dump(meta, f, indent=1)
        acc = sum(out[k]["predicted_label"] == out[k]["label"] for k in out) / len(out)
        print(f"fold {fold} done: {len(idx)} examples, {seconds:.0f}s, accuracy {acc:.4f}", flush=True)


if __name__ == "__main__":
    main()