"""Contextual calibration for label-bias correction (Zhao et al. 2021, "Calibrate Before Use").

Why: zero-shot LLM classifiers are biased toward particular labels regardless of the input
(Step 1 found Llama collapses "neutral" to 0.04 of its predictions). Contextual calibration
estimates that bias by scoring CONTENT-FREE inputs (where the true answer is undefined, so any
preference is pure bias), then rescales every prediction to cancel it.

Method: let p_cf = mean option-probability vector on content-free inputs. The calibrated
probability is proportional to p(y | x) / p_cf(y), renormalised (a diagonal W = diag(1/p_cf)).
This is parameter-free and needs no labels — it only re-reads the model with a few dummy inputs.

We report accuracy and the predicted-label distribution before and after, so the effect on the
label bias is visible (the Llama neutral-collapse case is the headline).
"""
from __future__ import annotations

import numpy as np

from .prompts import PromptConfig
from .scoring import predict_scores

# Content-free premise/hypothesis pairs (Zhao et al. use "N/A", empty, and "[MASK]").
CONTENT_FREE = [("N/A", "N/A"), ("", ""), ("[MASK]", "[MASK]")]


def content_free_probs(model, tok, cfg: PromptConfig, method: str = "sequence",
                       demos=(), cf_inputs=CONTENT_FREE, batch_size: int = 8) -> np.ndarray:
    """Mean option-probability vector [E, N, C] on content-free inputs = the model's label bias."""
    items = [((p, h), 0) for p, h in cf_inputs]      # label is ignored
    r = predict_scores(model, tok, items, cfg, demos=demos, method=method,
                       batch_size=batch_size, progress=False)
    return np.asarray(r["probs"], dtype=float).mean(0)


def calibrate_probs(probs, p_cf) -> np.ndarray:
    """Apply W = diag(1/p_cf): calibrated ∝ probs / p_cf, renormalised. probs is [N,3] or [3]."""
    probs = np.asarray(probs, dtype=float)
    w = 1.0 / np.clip(np.asarray(p_cf, dtype=float), 1e-8, None)
    cal = probs * w
    return cal / cal.sum(-1, keepdims=True)


def apply_calibration(probs, p_cf) -> tuple[np.ndarray, list[int]]:
    """Return (calibrated_probs [N,3], predicted labels)."""
    cal = calibrate_probs(probs, p_cf)
    return cal, cal.argmax(-1).tolist()
