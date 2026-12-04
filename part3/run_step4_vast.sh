#!/bin/bash
# Project 3, Step 4 — generate the 15-fold vectors for the cross-project comparison (vast.ai, no SLURM).
# Run from part3/:  cd ~/nlp2proj/part3 && bash run_step4_vast.sh
# Produces: zero-shot + few-shot working-set vectors (predict.py, one pass each) and the LoRA 15-fold
# confirmation vector per model (step4.py). The P1/P2 vectors come from your earlier projects.

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p predictions results_p3/step4

python -c "from nli3 import compare, step4, predict; print('nli3 Step-4 imports OK')"
STEP0=data/step0_data.pkl

# --- zero-shot 15-fold vectors (locked prompt; contextual calibration for the Qwen models) ---
echo "=====  zero-shot working-set passes  ====="
python -m nli3.predict --step0 $STEP0 --model qwen-3b   --split working_set --template snli_annotator --calibrate --batch_size 64 --out predictions
python -m nli3.predict --step0 $STEP0 --model qwen-0.5b --split working_set --template snli_annotator --calibrate --batch_size 64 --out predictions
python -m nli3.predict --step0 $STEP0 --model llama-3b  --split working_set --template snli_annotator             --batch_size 64 --out predictions

# --- few-shot 15-fold vectors (12 demos = 4 per class, balanced) ---
echo "=====  few-shot working-set passes  ====="
for M in qwen-3b qwen-0.5b llama-3b; do
  python -m nli3.predict --step0 $STEP0 --model $M --split working_set --template snli_annotator \
    --shots_per_class 4 --demo_seed 0 --batch_size 32 --out predictions
done

# --- LoRA 15-fold confirmation vectors (the expensive part: 15 train+eval per model) ---
echo "=====  LoRA 15-fold confirmation  ====="
for M in qwen-3b qwen-0.5b llama-3b; do
  ( set -e
    python -m nli3.step4 --step0 $STEP0 --model $M --batch_size 16 --out results_p3/step4
  ) || echo "!!! $M LoRA 15-fold failed — continuing"
done

echo "ALL DONE.  working-set metrics in predictions/, LoRA vectors in results_p3/step4/"
# Copy back:  scp -P <PORT> -r root@<IP>:~/nlp2proj/part3/predictions root@<IP>:~/nlp2proj/part3/results_p3/step4 ...
# The TEST split is used ONCE, later, for the final table (predict.py --split test --allow_test).
