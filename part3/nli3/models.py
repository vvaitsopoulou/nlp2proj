"""Model registry, loading and chat-template rendering (audit items 11 and 12).

Item 11: every model is addressed by a short key; any model can take a LoRA adapter.
Item 12: chat templates add hidden text. Llama 3.x writes "Cutting Knowledge Date"
and "Today Date: <today>" into its system turn, so its prompt changes from day to
day unless ``date_string`` is fixed. We fix it here and save the fully rendered
prompt next to every result, so the exact model input is always on record.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

REGISTRY = {
    "qwen-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen-3b": "Qwen/Qwen2.5-3B-Instruct",
    "llama-3b": "meta-llama/Llama-3.2-3B-Instruct",
}

# Passed to every apply_chat_template call. Templates ignore unknown variables, so this
# is a no-op for Qwen and pins Llama's "Today Date" line to its documented default.
CHAT_KWARGS = {"date_string": "26 Jul 2024"}


def resolve(model: str) -> str:
    """Registry key -> HF id. A raw HF id or a local path passes through unchanged."""
    return REGISTRY.get(model, model)


def model_tag(model: str) -> str:
    """File-name-safe short name: the registry key, else the last path component."""
    if model in REGISTRY:
        return model
    return Path(str(model).rstrip("/")).name.replace("/", "_")


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_dtype(device: str):
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _dtype_kwargs(dtype) -> dict:
    """Version-dependent from_pretrained kwargs. transformers >= 4.56 takes `dtype` (older
    only `torch_dtype`). transformers >= 5 defaults `use_kernels=True` for some models, which
    pulls a prebuilt CUDA kernel from the Hub that is ABI-incompatible with vendor torch builds
    (e.g. the vast.ai nvcr container: `undefined symbol: ...CUDAErrorLogCapture...`). Force it
    off so the native PyTorch implementation is used -- same math, no Hub kernel."""
    import transformers
    from packaging.version import Version

    v = Version(transformers.__version__.split("+")[0])
    kw = {"dtype": dtype} if v >= Version("4.56.0") else {"torch_dtype": dtype}
    if v >= Version("5.0.0"):
        kw["use_kernels"] = False
    return kw


def load_tokenizer(model: str, padding_side: str = "left"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(resolve(model))
    if tok.pad_token is None:            # Llama 3.2 ships without a pad token
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side      # left for batched inference, right for training
    return tok


def load_model(model: str, adapter: str | None = None, device: str | None = None,
               dtype=None, merge_adapter: bool = True):
    """Load a causal LM (optionally with a LoRA adapter) in eval mode."""
    from transformers import AutoModelForCausalLM

    device = device or best_device()
    dtype = dtype or default_dtype(device)
    m = AutoModelForCausalLM.from_pretrained(resolve(model), **_dtype_kwargs(dtype))
    if adapter is not None:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, adapter)
        if merge_adapter:                # same outputs, no adapter overhead at inference
            m = m.merge_and_unload()
    neutralise_generation_config(m)
    return m.to(device).eval()


def neutralise_generation_config(model) -> None:
    """Item 3b: drop the model's sampling defaults (Qwen2.5: top_k=20, top_p=0.8,
    temperature=0.7, repetition_penalty=1.05). Depending on the transformers version,
    generate() fills unset fields from model.generation_config, so the only safe
    default is an empty one. The original is kept for reporting."""
    from transformers import GenerationConfig

    orig = model.generation_config
    model.nli3_original_generation_config = {
        k: getattr(orig, k, None) for k in ("do_sample", "temperature", "top_p", "top_k",
                                            "repetition_penalty", "max_new_tokens")}
    model.generation_config = GenerationConfig(
        bos_token_id=orig.bos_token_id, eos_token_id=orig.eos_token_id, pad_token_id=orig.pad_token_id)


# ------------------------------------------------------------------------- rendering
def render(tok, messages: list[dict], add_generation_prompt: bool) -> str:
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, **CHAT_KWARGS
    )


def _ids(tok, text: str) -> list[int]:
    # The rendered string already contains every special token (BOS included), so the
    # tokenizer must not add its own. Rendering to a string first also sidesteps the
    # version-dependent return types of apply_chat_template(tokenize=True).
    return tok(text, add_special_tokens=False)["input_ids"]


def encode_prompt(tok, messages: list[dict]) -> list[int]:
    """Token ids of the prompt up to and including the assistant header."""
    return _ids(tok, render(tok, messages, add_generation_prompt=True))


def encode_with_answer(tok, messages: list[dict], answer: str) -> tuple[list[int], list[int]]:
    """(prompt_ids, completion_ids) for `messages` followed by an assistant `answer`.

    prompt_ids are exactly what inference feeds the model; completion_ids are the
    template's continuation (answer + end-of-turn token). Tokenizing the two parts
    separately guarantees the training prompt equals the inference prompt even if a
    tokenizer could merge tokens across the boundary.
    """
    prompt_str = render(tok, messages, add_generation_prompt=True)
    full_str = render(tok, messages + [{"role": "assistant", "content": answer}],
                      add_generation_prompt=False)
    if not full_str.startswith(prompt_str):
        raise ValueError(
            "chat template is not prefix-stable: the prompt with a generation header is not "
            "a prefix of the conversation with the answer. Inspect render() for this model."
        )
    return _ids(tok, prompt_str), _ids(tok, full_str[len(prompt_str):])


def save_rendered(tok, messages: list[dict], path: str | Path, extra: dict | None = None) -> dict:
    """Write the exact model input (string + token count) to a JSON file (item 12)."""
    text = render(tok, messages, add_generation_prompt=True)
    rec = {
        "tokenizer": getattr(tok, "name_or_path", None),
        "chat_kwargs": CHAT_KWARGS,
        "n_tokens": len(_ids(tok, text)),
        "rendered": text,
        **(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return rec


def versions() -> dict:
    import transformers

    out = {"torch": torch.__version__, "transformers": transformers.__version__}
    for name in ("peft", "accelerate", "datasets"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    out["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return out
