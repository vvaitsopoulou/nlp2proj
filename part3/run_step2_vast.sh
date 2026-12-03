#!/bin/bash
# Project 3, Step 2 sweep — vast.ai / bare GPU box (NO SLURM).
# Run from inside part3/:   cd ~/nlp2proj/part3 && bash run_step2_vast.sh
# Needs: deps installed (transformers accelerate scikit-learn), data/step0_data.pkl present,
# and `huggingface-cli login` done if llama-3b is in MODELS.

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # reduce fragmentation on the 32 GB card
cd "$(dirname "$0")"
mkdir -p results_p3/step2

python -c "from nli3 import step2, calibrate, retrieval; print('nli3 Step-2 imports OK')"
python -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

STEP0=data/step0_data.pkl
MODELS="qwen-0.5b qwen-3b llama-3b"      # drop llama-3b to skip the gated model
AXES="instruction instruction_paraphrase verbalizer option_order calibration shots which_demos demo_order demo_labels demo_placement decoding"
BATCH=32                                  # safe on 32 GB with the last-position-logits fix; bump to 64 if you want

for M in $MODELS; do
  for AX in $AXES; do
    echo "=====  $M / $AX  ($(date +%H:%M:%S))  ====="
    ( set -e
      python -m nli3.step2 --step0 $STEP0 --model $M --axis $AX --split screen --batch_size $BATCH --out results_p3/step2
    ) || echo "!!! $M/$AX failed — continuing"
  done
done
echo "ALL DONE.  results in results_p3/step2"
