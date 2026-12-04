#!/bin/bash
# Project 3, Step 5 — out-of-domain evaluation on MultiNLI (vast.ai, no SLURM).
# Run from part3/:  cd ~/nlp2proj/part3 && bash run_step5_vast.sh
# Trains ONE final SNLI LoRA adapter per model (reused for Steps 5-8), then scores zero-shot and
# LoRA on MNLI matched + mismatched. Inference-only apart from the 3 one-off adapter trainings.

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p results_p3/step5 lora-models

python -c "from nli3 import ood; import datasets; print('nli3 Step-5 imports OK, datasets', datasets.__version__)"
STEP0=data/step0_data.pkl
TGT="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"

# 1) one final SNLI-trained LoRA adapter per model (locked Step-3 config), if not already present
for M in qwen-3b qwen-0.5b llama-3b; do
  ADP=lora-models/${M}-s0-f0-r16-lr0.0002-completion-seed0/adapter
  if [ ! -d "$ADP" ]; then
    echo "=====  train final adapter: $M  ====="
    ( set -e
      python -m nli3.finetune --step0 $STEP0 --cv_seed 0 --fold 0 --model $M \
        --template snli_annotator --r 16 --alpha 32 --targets $TGT \
        --lr 2e-4 --epochs 2 --loss_mask completion --batch_size 16 --eval_batch_size 8 --out lora-models
    ) || echo "!!! $M adapter training failed — continuing"
  fi
done

# 2) MNLI matched + mismatched: zero-shot (calibrate Qwen only) and LoRA, per model
for M in qwen-3b qwen-0.5b llama-3b; do
  CAL=""; [ "$M" != "llama-3b" ] && CAL="--calibrate"   # locked config: calibration for Qwen only
  ADP=lora-models/${M}-s0-f0-r16-lr0.0002-completion-seed0/adapter
  echo "=====  MNLI eval: $M  ====="
  ( set -e
    python -m nli3.ood --model $M --which both $CAL           --batch_size 48 --out results_p3/step5
    [ -d "$ADP" ] && python -m nli3.ood --model $M --which both --adapter $ADP --batch_size 48 --out results_p3/step5
  ) || echo "!!! $M OOD eval failed — continuing"
done
echo "ALL DONE.  results in results_p3/step5"
# Optional few-shot OOD (the plan's third condition): add  --shots_per_class 4  to a zero-shot line above.
