#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

PROJECT_HOME=${HOME}/lucy/nlp1-student
cd "${PROJECT_HOME}/part3"
source "${PROJECT_HOME}/.venv/bin/activate"

FT="python utils/fine_tuning_nli.py --input_path data/snli_cv_seed0.pkl --folds 0"

# learning curve: how much training data is needed?
$FT --output_dir lora-nli/n1000  --max_train 1000
$FT --output_dir lora-nli/n5000  --max_train 5000
$FT --output_dir lora-nli/full                       # all ~32k

# LoRA settings, at 5k examples (cheap)
$FT --output_dir lora-nli/n5000-r2   --max_train 5000 --r 2  --lora_alpha 4
$FT --output_dir lora-nli/n5000-r32  --max_train 5000 --r 32 --lora_alpha 64
$FT --output_dir lora-nli/n5000-all  --max_train 5000 --targets all

# evaluate every adapter on fold 0's validation set (8000 examples)
for D in n1000 n5000 full n5000-r2 n5000-r32 n5000-all; do
  python utils/generate_nli.py --model_name qwen-0.5b-instruct-ft-lora --adapter_path lora-nli/$D \
    --input_path data/snli_cv_seed0.pkl --folds 0 --output_path predictions-ft/$D
done