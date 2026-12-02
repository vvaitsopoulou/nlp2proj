import re
from collections import defaultdict, Counter

URL_PATTERN = re.compile(r"https?://|www\.", re.IGNORECASE)


def clean_snli(split):
    # pairs that got different labels from annotators are ambiguous, drop them all
    pair_labels = defaultdict(set)
    for ex in split:
        if ex["label"] != -1:
            pair_labels[(ex["premise"], ex["hypothesis"])].add(ex["label"])

    rules = {
      "no gold label": lambda ex: ex["label"] == -1,
      "identical but not entailment": lambda ex: ex["premise"] == ex["hypothesis"] and ex["label"] != 0,
      "conflicting labels": lambda ex: len(pair_labels[(ex["premise"], ex["hypothesis"])]) > 1,
      "hypothesis too short": lambda ex: len(ex["hypothesis"].split()) <= 1,
      "contains url": lambda ex: URL_PATTERN.search(ex["premise"]) or URL_PATTERN.search(ex["hypothesis"]),
    }

    pairs = []
    dropped = Counter()
    for ex in split:
        reason = next((name for name, rule in rules.items() if rule(ex)), None)
        if reason:
            dropped[reason] += 1
        else:
            pairs.append(((ex["premise"], ex["hypothesis"]), ex["label"]))
    return pairs, dropped
