#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/lucy/nlp1-student
cd "${PROJECT_HOME}/part3"
source "${PROJECT_HOME}/.venv/bin/activate"

# 1. full fine-tuning on the remaining folds
python utils/fine_tuning_nli.py --input_path data/snli_cv_seed0.pkl --output_dir lora-nli/full --folds 1 2 3 4

# 2. evaluate on all 5 CV folds
python utils/generate_nli.py --model_name qwen-0.5b-instruct-ft-lora --adapter_path lora-nli/full \
  --input_path data/snli_cv_seed0.pkl --output_path predictions-ft-cv

# 3. robustness for the fine-tuned models (fold-0 adapters)
for D in full n1000; do
  for T in snli_screen mnli_ood stress_negation stress_tautology; do
    python utils/generate_nli.py --model_name qwen-0.5b-instruct-ft-lora --adapter_path lora-nli/$D \
      --input_path data/$T.pkl --folds 0 --output_path predictions-robust-ft/$D/$T
  done
done

date '+[%H:%M:%S-%d/%m/%y]'