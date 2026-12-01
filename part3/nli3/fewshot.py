"""Few-shot demonstrations (audit item 4).

Tutorial problems fixed here:
* `num_examples_per_class` > 1 was ignored (only chosen_index[0] was used) -> k is honoured.
* demos always came in class order 0, 1, 2 (recency bias toward the last class)
  -> order is "shuffle" (seeded), "interleaved" or "blocked", and recorded.
* demos were appended to the system message -> placement is a PromptConfig choice;
  the default renders them as user/assistant turns.
* demo sets were not saved -> save_demos() writes them with their seed and settings.

Demos must come from the training pool OUTSIDE the 40k working set (see data.py),
so one inference pass over the working set stays valid for all 15 CV folds.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .prompts import unpack


def sample_demos(pool, n_per_class: int, seed: int, order: str = "shuffle",
                 label_mode: str = "gold", exclude: set | None = None) -> list[dict]:
    """Draw n_per_class demos per label from `pool` ((premise, hypothesis), label) items.

    order:      "shuffle" (seeded random), "interleaved" (E, N, C, E, N, C, ...),
                "blocked" (all E, then all N, then all C)
    label_mode: "gold", "random" (uniform over the 3 labels, Min et al. 2022) or
                "flipped" (always a wrong label)
    exclude:    (premise, hypothesis) keys that must never be used as demos
    """
    if order not in ("shuffle", "interleaved", "blocked"):
        raise ValueError(f"unknown order {order!r}")
    if label_mode not in ("gold", "random", "flipped"):
        raise ValueError(f"unknown label_mode {label_mode!r}")
    rng = random.Random(seed)
    by_label = {0: [], 1: [], 2: []}
    for i, item in enumerate(pool):
        p, h, l = unpack(item)
        if exclude and (p, h) in exclude:
            continue
        by_label[l].append(i)
    picked = {l: rng.sample(idx, n_per_class) for l, idx in by_label.items()}

    if order == "blocked":
        seq = [(l, i) for l in (0, 1, 2) for i in picked[l]]
    elif order == "interleaved":
        seq = [(l, picked[l][j]) for j in range(n_per_class) for l in (0, 1, 2)]
    else:
        seq = [(l, i) for l in (0, 1, 2) for i in picked[l]]
        rng.shuffle(seq)

    demos = []
    for gold, i in seq:
        p, h, _ = unpack(pool[i])
        if label_mode == "gold":
            shown = gold
        elif label_mode == "random":
            shown = rng.randrange(3)
        else:
            shown = rng.choice([x for x in (0, 1, 2) if x != gold])
        demos.append({"premise": p, "hypothesis": h, "label": gold,
                      "shown_label": shown, "pool_index": i})
    return demos


def as_tuples(demos: list[dict]) -> list[tuple]:
    """Demos in the (premise, hypothesis, shown_label) form build_messages expects."""
    return [(d["premise"], d["hypothesis"], d["shown_label"]) for d in demos]


def save_demos(demos: list[dict], path, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "demos": demos}, indent=2, ensure_ascii=False))


def load_demos(path) -> tuple[list[dict], dict]:
    d = json.loads(Path(path).read_text())
    return d["demos"], d["meta"]
