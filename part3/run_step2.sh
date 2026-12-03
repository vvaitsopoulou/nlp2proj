#!/bin/bash
#SBATCH --job-name=p3-step2
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/step2_%j.out
# #SBATCH --account=<your-course-account>   # add if the job is rejected for a missing/invalid account

# Project 3, Step 2: prompt-sensitivity sweep (instructions, demonstrations, decoding).
# Needs nli3/ + data/step0_data.pkl. Submit from part3/:  mkdir -p logs && sbatch run_step2.sh
# Each axis is screened on the 2k dev screening set for all three models.

set -e
cd "$SLURM_SUBMIT_DIR"
module load 2024                      # same env as Step 1 (numpy>=2, jinja2>=3, scikit-learn, in ~/.local)
python3 -c "from nli3 import step2, calibrate, retrieval; print('nli3 Step-2 imports OK')"
python3 -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

export STEP0=data/step0_data.pkl
MODELS="qwen-0.5b qwen-3b llama-3b"   # drop llama-3b if not granted
AXES="instruction instruction_paraphrase verbalizer option_order calibration shots which_demos demo_order demo_labels demo_placement decoding"

for M in $MODELS; do
  for AX in $AXES; do
    echo "=====  $M / $AX  ====="
    ( set -e
      python3 -m nli3.step2 --step0 $STEP0 --model $M --axis $AX --split screen --batch_size 64 --out results_p3/step2
    ) || echo "!!! $M/$AX failed — continuing"
  done
done
echo "ALL DONE. Copy back:  results_p3/step2"
# Confirmation of the chosen per-model config on the 15 working-set folds is a SEPARATE, small
# run decided after Part B picks winners — see the notebook's 2.8 cell for the exact command.
