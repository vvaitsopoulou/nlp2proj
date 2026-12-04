"""Prompt building for NLI (SNLI / MultiNLI) with chat LLMs.

Shared by generate_nli.py and (later) fine-tuning, so the model sees exactly
the same prompt format at training and inference time.

Label convention (same as the Hugging Face SNLI / MultiNLI datasets):
    0 = entailment, 1 = neutral, 2 = contradiction
"""
import re

LABEL_LETTERS = ["A", "B", "C"]
LABEL_NAMES = ["entailment", "neutral", "contradiction"]

INSTRUCTIONS = {
    # Plain task description with label names
    "basic": (
        "You are given a premise and a hypothesis. Decide whether the premise entails "
        "the hypothesis, contradicts it, or neither.\n"
        "Options: (A) entailment, (B) neutral, (C) contradiction.\n"
        "Answer with a single letter (A, B or C)."
    ),
    # Same, but every label is defined
    "definitions": (
        "You are given a premise and a hypothesis.\n"
        "(A) entailment: if the premise is true, the hypothesis must also be true.\n"
        "(B) neutral: given the premise, the hypothesis may or may not be true.\n"
        "(C) contradiction: if the premise is true, the hypothesis must be false.\n"
        "Answer with a single letter (A, B or C)."
    ),
    # Everyday-language question instead of NLI terminology
    "question": (
        "Read the premise and the hypothesis. If the premise is true, is the hypothesis true?\n"
        "Options: (A) yes, definitely, (B) maybe, (C) no, definitely not.\n"
        "Answer with a single letter (A, B or C)."
    ),
}


def format_user(premise: str, hypothesis: str) -> str:
    return f"Premise: {premise}\nHypothesis: {hypothesis}\nAnswer:"


def build_messages(premise, hypothesis, instruction, demos=()):
    """Chat messages for one example.

    demos: list of (premise, hypothesis, label) shown as earlier user/assistant
    turns (few-shot). The last user turn is the example to classify.
    """
    messages = [{"role": "system", "content": instruction}]
    for p, h, label in demos:
        messages.append({"role": "user", "content": format_user(p, h)})
        messages.append({"role": "assistant", "content": LABEL_LETTERS[label]})
    messages.append({"role": "user", "content": format_user(premise, hypothesis)})
    return messages


def normalize_item(item):
    """Return (premise, hypothesis, label) from the formats we may find in a pickle:
    ((premise, hypothesis), label), (premise, hypothesis, label) or a dict."""
    if isinstance(item, dict):
        return item["premise"], item["hypothesis"], int(item["label"])
    if len(item) == 3:
        p, h, label = item
        return p, h, int(label)
    if len(item) == 2 and isinstance(item[0], (tuple, list)) and len(item[0]) == 2:
        (p, h), label = item
        return p, h, int(label)
    raise ValueError(f"Unrecognised example format: {item!r:.200}")


_LETTER_AT_START = re.compile(r"^\W*\(?([ABC])\b")
_LETTER_ANYWHERE = re.compile(r"\b([ABC])\b")
_NAME = re.compile(r"\b(entailment|neutral|contradiction)\b", re.IGNORECASE)


def parse_answer(text: str) -> int:
    """Map a generated string to a label; -1 if nothing usable.

    Order: a letter at the very start, then the first standalone letter
    (so 'Answer: B' -> B, but the 'A' inside 'Apple' does not count),
    then a label name. Returns -1 otherwise.
    """
    for pattern in (_LETTER_AT_START, _LETTER_ANYWHERE):
        m = pattern.search(text)
        if m:
            return LABEL_LETTERS.index(m.group(1))
    m = _NAME.search(text)
    if m:
        return LABEL_NAMES.index(m.group(1).lower())
    return -1