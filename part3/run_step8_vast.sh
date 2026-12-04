#!/bin/bash
# Project 3, Step 8 — selective prediction / abstention study (vast.ai, no SLURM). Inference only.
# Run from part3/:  cd ~/nlp2proj/part3 && bash run_step8_vast.sh
# For each system and set, scores the primary prompt + 9 meaning-preserving instruction rewrites,
# so the notebook can compare MaxProb vs prompt-agreement by risk-coverage. Reuses Step-5 adapters.

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p results_p3/step8

python -c "from nli3 import selective; print('nli3 Step-8 imports OK')"
STEP0=data/step0_data.pkl
LIM=1500          # items per set (SNLI/MNLI; Breaking NLI is sampled to this too to bound the 9x cost)

run () {  # run <model> <adapterflag> <calflag>
  M=$1; ADP=$2; CAL=$3
  for S in snli mnli breaking; do
    echo "=====  $M $CAL / $S  ====="
    ( set -e
      python -m nli3.selective --step0 $STEP0 --model $M $ADP $CAL --set $S --limit $LIM --batch_size 48 --out results_p3/step8
    ) || echo "!!! $M/$S failed — continuing"
  done
}

A05=lora-models/qwen-0.5b-s0-f0-r16-lr0.0002-completion-seed0/adapter
A3=lora-models/qwen-3b-s0-f0-r16-lr0.0002-completion-seed0/adapter

run qwen-3b   ""              "--calibrate"     # best zero-shot (calibrated)
[ -d "$A3" ]  && run qwen-3b   "--adapter $A3"  ""   # LoRA 3B
[ -d "$A05" ] && run qwen-0.5b "--adapter $A05" ""   # LoRA 0.5B

echo "ALL DONE.  results in results_p3/step8"
