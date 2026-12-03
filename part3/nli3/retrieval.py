"""Demonstration selection for the few-shot 'which demos' axis (Step 2).

Beyond random balanced demos (fewshot.sample_demos), Step 2 compares:
  * random unbalanced  — ignore class balance (tests whether the balance matters)
  * nearest-neighbour  — per test item, retrieve the most lexically similar pool items
                         (Liu et al. 2022 found retrieved demos beat random ones). We use
                         TF-IDF cosine over premise+hypothesis: a cheap, dependency-light
                         lexical retriever (sklearn only). Semantic retrieval with a sentence
                         encoder is a possible extension; we state the lexical proxy.
  * hard               — demos whose own premise/hypothesis have LOW lexical overlap, i.e.
                         examples the hypothesis-only / overlap shortcut cannot solve
                         (a proxy for "teach real inference"; a cleaner version would use
                         the P2 hypothesis-only model's errors).
"""
from __future__ import annotations

import random

from .prompts import unpack


def _overlap(premise: str, hypothesis: str) -> float:
    a, b = set(premise.lower().split()), set(hypothesis.lower().split())
    return len(a & b) / max(1, len(b))


def hard_pool(demo_pool, max_overlap: float = 0.5) -> list:
    """Pool items whose hypothesis shares at most `max_overlap` of its words with the premise."""
    return [it for it in demo_pool if _overlap(*unpack(it)[:2]) <= max_overlap]


class TfidfDemoRetriever:
    """Per-item nearest-neighbour demos by TF-IDF cosine over 'premise hypothesis'."""

    def __init__(self, demo_pool):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.pool = list(demo_pool)
        texts = [f"{p} {h}" for p, h, _ in map(unpack, self.pool)]
        self.vec = TfidfVectorizer(min_df=1).fit(texts)
        self.M = self.vec.transform(texts)              # [n_pool, V], L2-normalised by default

    def nearest(self, premise: str, hypothesis: str, n: int, balanced: bool = True,
                exclude_pairs: set | None = None) -> list[dict]:
        import numpy as np

        q = self.vec.transform([f"{premise} {hypothesis}"])
        sims = (self.M @ q.T).toarray().ravel()
        order = np.argsort(-sims)
        picked, per_class = [], {0: 0, 1: 0, 2: 0}
        cap = n // 3 if balanced else n
        for idx in order:
            p, h, l = unpack(self.pool[idx])
            if exclude_pairs and (p, h) in exclude_pairs:
                continue
            if balanced and per_class[l] >= cap:
                continue
            picked.append({"premise": p, "hypothesis": h, "label": l, "shown_label": l,
                           "pool_index": int(idx), "sim": float(sims[idx])})
            per_class[l] += 1
            if len(picked) >= (cap * 3 if balanced else n):
                break
        return picked


def unbalanced_demos(demo_pool, n: int, seed: int, label_mode: str = "gold") -> list[dict]:
    """n demos sampled uniformly from the pool, NOT stratified by class."""
    rng = random.Random(seed)
    idxs = rng.sample(range(len(demo_pool)), n)
    out = []
    for i in idxs:
        p, h, l = unpack(demo_pool[i])
        shown = l if label_mode == "gold" else (rng.randrange(3) if label_mode == "random"
                                                else rng.choice([x for x in (0, 1, 2) if x != l]))
        out.append({"premise": p, "hypothesis": h, "label": l, "shown_label": shown, "pool_index": i})
    return out
