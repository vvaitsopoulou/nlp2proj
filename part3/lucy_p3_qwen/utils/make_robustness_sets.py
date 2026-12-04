"""Build the robustness test sets for slide 4, all in the layout generate_nli.py reads.

All sets use the SAME demonstration pool as snli_screen.pkl ("training"), so few-shot
prompts are identical to the in-distribution runs and the calibration priors from
predictions-calib/ can be reused unchanged.

Creates in data/:
  mnli_ood.pkl          MultiNLI (validation_mismatched by default): other genres
                        (fiction, letters, government, telephone speech, ...), same labels
  stress_negation.pkl   screen set, hypothesis + " and false is not true"   (Naik et al., 2018)
  stress_tautology.pkl  screen set, hypothesis + " and true is true"        (Naik et al., 2018)
The appended clauses are always true, so the gold label does not change. A model that
relies on surface cues ("not" -> contradiction, word overlap -> entailment) is fooled.

Usage (login node, once):
  python utils/make_robustness_sets.py --data_dir data
"""
import argparse
import os
import pickle
import random

from nli_prompts import normalize_item


def strip_end(h):
    h = h.strip()
    return h[:-1] if h.endswith(".") else h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--n_mnli", type=int, default=2000)
    ap.add_argument("--mnli_split", default="validation_mismatched",
                    choices=["validation_matched", "validation_mismatched"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_mnli", action="store_true")
    args = ap.parse_args()

    screen = pickle.load(open(os.path.join(args.data_dir, "snli_screen.pkl"), "rb"))[0][0]
    pool, clean = screen["training"], [normalize_item(x) for x in screen["validation"]]

    def save(name, validation):
        with open(os.path.join(args.data_dir, name), "wb") as f:
            pickle.dump([{0: {"training": pool, "validation": validation}}], f)
        print(f"{name}: {len(validation)} examples, e.g. {validation[0]}")

    save("stress_negation.pkl", [(p, strip_end(h) + " and false is not true.", l) for p, h, l in clean])
    save("stress_tautology.pkl", [(p, strip_end(h) + " and true is true.", l) for p, h, l in clean])

    if not args.skip_mnli:
        from datasets import load_dataset
        ds = load_dataset("nyu-mll/multi_nli")[args.mnli_split]
        rows = [(x["premise"], x["hypothesis"], int(x["label"]), x["genre"]) for x in ds if x["label"] in (0, 1, 2)]
        rows = random.Random(args.seed).sample(rows, args.n_mnli)
        save("mnli_ood.pkl", [(p, h, l) for p, h, l, _ in rows])
        with open(os.path.join(args.data_dir, "mnli_ood_genres.pkl"), "wb") as f:
            pickle.dump([g for *_, g in rows], f)      # same order as the examples, for a per-genre breakdown


if __name__ == "__main__":
    main()