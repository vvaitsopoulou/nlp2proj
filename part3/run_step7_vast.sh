#!/bin/bash
# Project 3, Step 7 — adversarial stress tests (vast.ai, no SLURM). All inference; reuses Step-5 adapters.
# Run from part3/:  cd ~/nlp2proj/part3 && bash run_step7_vast.sh

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p results_p3/step7

python -c "from nli3 import stress; import datasets; print('nli3 Step-7 imports OK')"

# Breaking NLI (primary), swap symmetry, hypothesis-only probe — zero-shot (calibrate Qwen) + LoRA
for M in qwen-3b qwen-0.5b llama-3b; do
  CAL=""; [ "$M" != "llama-3b" ] && CAL="--calibrate"
  ADP=lora-models/${M}-s0-f0-r16-lr0.0002-completion-seed0/adapter
  echo "=====  stress: $M  ====="
  for T in breaking swap hyponly; do
    ( set -e
      python -m nli3.stress --model $M --test $T $CAL           --batch_size 48 --out results_p3/step7
      [ -d "$ADP" ] && python -m nli3.stress --model $M --test $T --adapter $ADP --batch_size 48 --out results_p3/step7
    ) || echo "!!! $M/$T failed — continuing"
  done
done
echo "ALL DONE.  results in results_p3/step7"
