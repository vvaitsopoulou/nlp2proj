#!/bin/bash
#SBATCH --time=00:40:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

PROJECT_HOME=${HOME}/lucy/nlp1-student
cd "${PROJECT_HOME}/part3"
source "${PROJECT_HOME}/.venv/bin/activate"

for T in mnli_ood stress_negation stress_tautology; do
  R="--input_path data/$T.pkl --output_path predictions-robust/$T --folds 0"
  python utils/generate_nli.py $R --instruction basic
  for S in 0 1 2 3 4; do
    python utils/generate_nli.py $R --k_per_class 2 --demo_order shuffled --demo_seed $S
  done
done