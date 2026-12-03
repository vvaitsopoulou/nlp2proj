#!/bin/bash
# Project 3, Step 3 (LoRA + references) sweep — vast.ai / bare GPU box (NO SLURM).
# Run from inside part3/:   cd ~/nlp2proj/part3 && bash run_step3_vast.sh
# Needs: deps + peft (pip install peft), data/step0_data.pkl, hf login for llama.
# Screens one CV fold (seed 0, fold 0); the winner is confirmed on all 15 folds afterwards.

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p results_p3/step3 lora-models

python -c "from nli3 import step3, finetune; print('nli3 Step-3 imports OK')"
python -c "import peft, torch; print('peft', peft.__version__, '| cuda', torch.cuda.get_device_name(0))"

STEP0=data/step0_data.pkl
SEED=0 ; FOLD=0

run () {  # run <batch> <model> <axis...>
  BATCH=$1 ; M=$2 ; shift 2
  for AX in "$@"; do
    echo "=====  $M / $AX  (bs=$BATCH, $(date +%H:%M:%S))  ====="
    ( set -e
      python -m nli3.step3 --step0 $STEP0 --model $M --axis $AX --cv_seed $SEED --fold $FOLD \
        --batch_size $BATCH --out results_p3/step3
    ) || echo "!!! $M/$AX failed — continuing"
  done
}

# Cheap first (probe = forward passes only), then LoRA hyperparams at n=2000, then the data curve.
# batch 32 for the 0.5B (proven), 16 for the 3B models so they fit the 32 GB card with headroom.
# full_ft only on the 0.5B (3B optimizer states don't fit 32 GB). llama gets the trajectory +
# probe so we can see whether fine-tuning fixes its neutral collapse (calibration couldn't).
run 32  qwen-0.5b  probe  rank targets lr epochs loss_mask  trajectory  full_ft
run 16  qwen-3b    probe  rank targets lr epochs loss_mask  trajectory
run 16  llama-3b   probe  trajectory

echo "ALL DONE.  results in results_p3/step3"
# Confirm the chosen config on all 15 folds BEFORE Step 4 (one train+eval per fold, paired with P1/P2):
#   for S in 0 3 5; do for F in 0 1 2 3 4; do
#     python -m nli3.finetune --step0 $STEP0 --cv_seed $S --fold $F --model qwen-3b \
#       --template snli_annotator --r <best> --lr <best> --out lora-models
#     python -m nli3.predict  --step0 $STEP0 --model qwen-3b --adapter lora-models/<run>/adapter \
#       --split fold --cv_seed $S --fold $F --template snli_annotator --out predictions
#   done; done
