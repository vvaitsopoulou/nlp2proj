"""Shared prompt definitions for 3-way NLI (audit items 5 and 6).

Every script builds its chat messages through this module, so the prompt used for
LoRA training is byte-for-byte the prompt used at inference time.

Conventions
-----------
* Label ids follow SNLI on Hugging Face: 0 = entailment, 1 = neutral, 2 = contradiction.
* An item is ``((premise, hypothesis), label)`` -- the format of the P2 working set.
* ``option_order`` lists label ids in display order: (0, 1, 2) shows
  (A) entailment, (B) neutral, (C) contradiction. Letter i always means label
  ``option_order[i]``, so permuting options never changes what a letter is scored as.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import permutations
from typing import Iterable, Sequence

LABELS = ("entailment", "neutral", "contradiction")
LETTERS = ("A", "B", "C")
ALL_OPTION_ORDERS = tuple(permutations(range(3)))

# Answer strings per verbalizer, indexed by LABEL id (not by display position).
VERBALIZERS = {
    "letters": None,                                   # answer = the option's letter
    "names": ("entailment", "neutral", "contradiction"),
    "yesno": ("yes", "maybe", "no"),
}
ANSWER_UNIT = {"letters": "letter", "names": "label", "yesno": "word"}

DEFINITIONS = (
    "the hypothesis is definitely true given the premise",
    "the hypothesis might or might not be true given the premise",
    "the hypothesis is definitely false given the premise",
)

# Instruction templates. Each needs {options} and {answer_unit}.
#
# The INSTRUCTION-axis templates (Step 2) hold the options block CONSTANT (same format,
# with definitions) and vary only the framing sentence(s), so the axis is a clean
# one-variable test of "does the instruction wording matter?" with the answer format fixed.
# This mirrors Webson & Pavlick (2022): irrelevant and misleading controls describe the
# task wrongly but keep the same options, testing whether the instruction adds anything
# over the label words themselves. The snli_annotator template states SNLI's own
# crowdworker convention (same photo; assume the caption is true), after Proebsting &
# Poliak (2024). Separate axes vary the verbalizer and option order.
_TAIL = "\n{options}\nRespond with the {answer_unit} of the correct option only."
TEMPLATES = {
    # --- instruction axis (options held constant: letters + definitions) ---
    "definitional": {"text": "You are given a premise and a hypothesis. Decide how the "
                     "hypothesis relates to the premise." + _TAIL, "with_definitions": True},
    "minimal": {"text": "Pick the option that describes how the hypothesis relates to the "
                "premise." + _TAIL, "with_definitions": True},
    "snli_annotator": {"text": "The premise is the caption of a photo. Assuming the caption is "
                       "a true description of the photo, and that both sentences are about the "
                       "same photo, decide how the hypothesis relates to the premise." + _TAIL,
                       "with_definitions": True},
    "expert": {"text": "You are an expert linguistic annotator for natural language inference. "
               "Judge carefully whether the premise entails, is neutral to, or contradicts the "
               "hypothesis." + _TAIL, "with_definitions": True},
    "irrelevant": {"text": "The following two lines are ingredients copied from a cooking "
                   "recipe." + _TAIL, "with_definitions": True},     # Webson & Pavlick irrelevant control
    "misleading": {"text": "Decide whether the two sentences below were written by the same "
                   "person." + _TAIL, "with_definitions": True},     # Webson & Pavlick misleading control
    # --- instruction-paraphrase axis: 5 rewrites of the definitional instruction ---
    "def_para_1": {"text": "Given a premise and a hypothesis, determine the inferential "
                   "relationship of the hypothesis to the premise." + _TAIL, "with_definitions": True},
    "def_para_2": {"text": "Read the premise, then the hypothesis, and classify how the second "
                   "follows from the first." + _TAIL, "with_definitions": True},
    "def_para_3": {"text": "Your task is natural language inference: say whether the hypothesis "
                   "follows from, is unrelated to, or conflicts with the premise." + _TAIL,
                   "with_definitions": True},
    "def_para_4": {"text": "Compare the hypothesis against the premise and label their logical "
                   "relationship." + _TAIL, "with_definitions": True},
    "def_para_5": {"text": "Decide what the premise lets you conclude about the hypothesis." + _TAIL,
                   "with_definitions": True},
}

# Axis groupings (used by step2.py; kept here so the templates and their roles live together).
INSTRUCTION_TEMPLATES = ["minimal", "definitional", "snli_annotator", "expert", "irrelevant", "misleading"]
PARAPHRASE_TEMPLATES = ["definitional", "def_para_1", "def_para_2", "def_para_3", "def_para_4", "def_para_5"]


@dataclass(frozen=True)
class PromptConfig:
    template: str = "definitional"
    verbalizer: str = "letters"
    option_order: tuple = (0, 1, 2)
    demo_placement: str = "turns"          # "turns" (user/assistant pairs) or "system" (tutorial)

    def __post_init__(self):
        if self.template not in TEMPLATES:
            raise ValueError(f"unknown template {self.template!r}; have {sorted(TEMPLATES)}")
        if self.verbalizer not in VERBALIZERS:
            raise ValueError(f"unknown verbalizer {self.verbalizer!r}")
        if tuple(sorted(self.option_order)) != (0, 1, 2):
            raise ValueError(f"option_order must be a permutation of (0, 1, 2), got {self.option_order}")
        if self.demo_placement not in ("turns", "system"):
            raise ValueError("demo_placement must be 'turns' or 'system'")
        object.__setattr__(self, "option_order", tuple(int(i) for i in self.option_order))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["option_order"] = list(self.option_order)
        return d

    @property
    def key(self) -> str:
        """Short stable id for file names, e.g. 'definitional-letters-012-turns-3f9a1c'."""
        h = hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:6]
        order = "".join(map(str, self.option_order))
        return f"{self.template}-{self.verbalizer}-{order}-{self.demo_placement}-{h}"


# ----------------------------------------------------------------------------- items
def unpack(item) -> tuple[str, str, int]:
    """((premise, hypothesis), label) or a dict -> (premise, hypothesis, label)."""
    if isinstance(item, dict):
        return item["premise"], item["hypothesis"], int(item["label"])
    (premise, hypothesis), label = item
    return premise, hypothesis, int(label)


def format_pair(premise: str, hypothesis: str) -> str:
    """Audit item 6: the pair is formatted explicitly, one field per line."""
    return f"Premise: {premise.strip()}\nHypothesis: {hypothesis.strip()}"


# --------------------------------------------------------------------------- options
def option_answers(cfg: PromptConfig) -> tuple[str, str, str]:
    """The three answer strings in DISPLAY order (what the model must produce)."""
    if cfg.verbalizer == "letters":
        return LETTERS
    words = VERBALIZERS[cfg.verbalizer]
    return tuple(words[label] for label in cfg.option_order)


def answer_for_label(label: int, cfg: PromptConfig) -> str:
    """Gold answer string for a label under this config (used as the LoRA target)."""
    return option_answers(cfg)[cfg.option_order.index(int(label))]


def label_for_option(i: int, cfg: PromptConfig) -> int:
    return cfg.option_order[i]


def options_block(cfg: PromptConfig) -> str:
    with_defs = TEMPLATES[cfg.template]["with_definitions"]
    lines = []
    for i, label in enumerate(cfg.option_order):
        name = LABELS[label]
        if cfg.verbalizer == "letters":
            head = f"({LETTERS[i]}) {name}"
        else:
            word = VERBALIZERS[cfg.verbalizer][label]
            head = f"- {word}" if word == name else f"- {word} ({name})"
        lines.append(f"{head}: {DEFINITIONS[label]}" if with_defs else head)
    return "\n".join(lines)


def system_text(cfg: PromptConfig) -> str:
    t = TEMPLATES[cfg.template]["text"]
    return t.format(options=options_block(cfg), answer_unit=ANSWER_UNIT[cfg.verbalizer])


# -------------------------------------------------------------------------- messages
def build_messages(
    premise: str,
    hypothesis: str,
    cfg: PromptConfig,
    demos: Sequence = (),
    answer_label: int | None = None,
) -> list[dict]:
    """Chat messages for one item.

    demos: sequence of (premise, hypothesis, shown_label). With demo_placement
    "turns" each demo is a user turn plus an assistant turn (audit item 4); with
    "system" they are appended to the system message, as in the tutorial.
    answer_label: if given, the gold assistant answer is appended (training target).
    """
    system = system_text(cfg)
    messages = []
    if demos and cfg.demo_placement == "system":
        blocks = [
            f"{format_pair(p, h)}\nAnswer: {answer_for_label(l, cfg)}" for p, h, l in demos
        ]
        system = system + "\n\nHere are some examples:\n\n" + "\n\n".join(blocks)
    messages.append({"role": "system", "content": system})
    if demos and cfg.demo_placement == "turns":
        for p, h, l in demos:
            messages.append({"role": "user", "content": format_pair(p, h)})
            messages.append({"role": "assistant", "content": answer_for_label(l, cfg)})
    messages.append({"role": "user", "content": format_pair(premise, hypothesis)})
    if answer_label is not None:
        messages.append({"role": "assistant", "content": answer_for_label(answer_label, cfg)})
    return messages


def messages_for_items(items: Iterable, cfg: PromptConfig, demos: Sequence = ()) -> list[list[dict]]:
    out = []
    for item in items:
        p, h, _ = unpack(item)
        out.append(build_messages(p, h, cfg, demos))
    return out
