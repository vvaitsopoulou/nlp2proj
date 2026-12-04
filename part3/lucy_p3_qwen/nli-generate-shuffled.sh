#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/lucy/nlp1-student
cd "${PROJECT_HOME}/part3"

echo "Activating environment"
source "${PROJECT_HOME}/.venv/bin/activate"

# Each configuration: screen set (evaluation) + calibration set (prior for the same prompt)
run_score() {
  python utils/generate_nli.py --folds 0 "$@" \
    --input_path data/snli_screen.pkl --output_path predictions-nli
  python utils/generate_nli.py --folds 0 "$@" \
    --input_path data/snli_calib.pkl --output_path predictions-calib
}

echo "== Shuffled demonstrations: other random orders / example sets"
run_score --k_per_class 2 --demo_order shuffled --demo_seed 1
run_score --k_per_class 2 --demo_order shuffled --demo_seed 2
run_score --k_per_class 2 --demo_order shuffled --demo_seed 3
run_score --k_per_class 2 --demo_order shuffled --demo_seed 4

echo "== Shuffled demonstrations with the 'question' instruction"
run_score --k_per_class 2 --demo_order shuffled --instruction question

date '+[%H:%M:%S-%d/%m/%y]'