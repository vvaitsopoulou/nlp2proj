"""Step 4 vector generation: the LoRA 15-fold confirmation vector, for pairing with P1/P2.

Zero-shot and few-shot 15-fold vectors come straight from predict.py --split working_set (one pass
over the 40k gives all 15 folds). This driver handles the expensive part: training the locked
Step-3 LoRA on each of the 15 (seed, fold) training splits and scoring its own held-out validation
split, returning the accuracies seed-major so compare.py can pair them with the P1/P2 vectors.

    python -m nli3.step4 --step0 data/step0_data.pkl --model qwen-3b --batch_size 16 --out results_p3/step4
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .models import model_tag

# The locked Step-3 config (rank 16, attention+MLP, 2 epochs, lr 2e-4, answer-only loss) on the
# locked Step-2 prompt. Trained on the full fold-training split (n_train=None).
LOCKED = dict(mode="lora", n_train=None, r=16, alpha=32,
              targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
              lr=2e-4, epochs=2.0, loss_mask="completion", template="snli_annotator", verbalizer="letters")


def main(argv=None):
    from .data import load_step0
    from .step3 import S3, run_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step0", default="data/step0_data.pkl")
    ap.add_argument("--model", default="qwen-3b")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 3, 5])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="results_p3/step4")
    ap.add_argument("--work", default="lora-models/_step4_work")
    a = ap.parse_args(argv)

    data = load_step0(a.step0)
    rows, vec = [], []
    for s in a.seeds:                                 # seed-major order matches P2's fold vectors
        for f in a.folds:
            s3 = S3(label=f"s{s}f{f}", model=a.model, train_batch_size=a.batch_size,
                    eval_batch_size=a.batch_size, **LOCKED)
            work = Path(a.work) / f"{model_tag(a.model)}_s{s}f{f}"
            print(f"=====  {a.model} LoRA  seed {s} fold {f}  =====", flush=True)
            try:
                r = run_config(s3, data, work, s, f)
            finally:
                shutil.rmtree(work, ignore_errors=True)
            vec.append(r["accuracy"])
            rows.append({"cv_seed": s, "fold": f, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                         "pred_distribution": r["pred_distribution"], "wall_seconds": r["wall_seconds"]})
            print(f"  s{s}f{f}: acc={r['accuracy']:.4f} f1={r['macro_f1']:.4f}", flush=True)

    out = Path(a.out) / f"{model_tag(a.model)}_lora_15fold"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fold_vector.json").write_text(json.dumps(
        {"model": a.model, "system": f"{model_tag(a.model)}-lora", "config": LOCKED,
         "fold_vector": vec, "mean": sum(vec) / len(vec), "folds": rows}, indent=2, default=str))
    print(f"-> {out}  mean={sum(vec) / len(vec):.4f}  (n={len(vec)})")


if __name__ == "__main__":
    main()
