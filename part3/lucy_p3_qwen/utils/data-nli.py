"""Build NLI pickles in the layout the scripts expect:
    [ {fold: {"training": [(premise, hypothesis, label), ...], "validation": [...]}} ]

SNLI cross-validation folds:
  python prepare_nli_data.py snli --n 40000 --k 5 --seed 0 --out data/snli_cv.pkl

MultiNLI as out-of-distribution data (one "fold" 0: training = demonstration pool,
validation = the OOD evaluation set):
  python prepare_nli_data.py mnli --n_eval 2000 --out data/mnli_ood.pkl

If Project 2 already has its own SNLI split, reuse that instead (or rebuild it with
the same code and seed), so LLM results are compared with Projects 1-2 on the
same examples.
"""
import argparse
import os
import pickle
import random

from datasets import load_dataset


def clean(split):
    # Label -1 = annotators did not agree; drop those
    return [(x["premise"], x["hypothesis"], int(x["label"])) for x in split if x["label"] in (0, 1, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["snli", "mnli"])
    ap.add_argument("--n", type=int, default=40000, help="SNLI: size of the subset used for CV")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n_eval", type=int, default=2000, help="MNLI: size of the OOD evaluation sample")
    ap.add_argument("--mnli_split", default="validation_mismatched",
                    choices=["validation_matched", "validation_mismatched"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.dataset == "snli":
        data = clean(load_dataset("stanfordnlp/snli")["train"])
        data = rng.sample(data, args.n)
        folds = {}
        for f in range(args.k):
            val = data[f::args.k]
            train = [x for i, x in enumerate(data) if i % args.k != f]
            folds[f] = {"training": train, "validation": val}
    else:
        ds = load_dataset("nyu-mll/multi_nli")
        pool = rng.sample(clean(ds["train"]), 5000)
        evaluation = rng.sample(clean(ds[args.mnli_split]), args.n_eval)
        folds = {0: {"training": pool, "validation": evaluation}}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump([folds], f)
    for k, v in folds.items():
        print(f"fold {k}: {len(v['training'])} training, {len(v['validation'])} validation")


if __name__ == "__main__":
    main()