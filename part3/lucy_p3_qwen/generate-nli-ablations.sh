#!/bin/bash
#SBATCH --time=00:30:00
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

# Each scoring configuration runs twice: on the screen set (evaluation)
# and on the calibration set (to estimate the label prior for that exact prompt)
run_score() {
  python utils/generate_nli.py --folds 0 "$@" \
    --input_path data/snli_screen.pkl --output_path predictions-nli
  python utils/generate_nli.py --folds 0 "$@" \
    --input_path data/snli_calib.pkl --output_path predictions-calib
}

echo "== Instruction wording"
run_score --instruction basic
run_score --instruction definitions
run_score --instruction question

echo "== Demonstrations: number, order, choice"
run_score --k_per_class 1
run_score --k_per_class 2
run_score --k_per_class 2 --demo_order shuffled
run_score --k_per_class 2 --demo_seed 1
run_score --k_per_class 2 --demo_seed 2

echo "== Sampling (generation; no calibration)"
GEN="--folds 0 --input_path data/snli_screen.pkl --output_path predictions-nli --method generate"
python utils/generate_nli.py $GEN
python utils/generate_nli.py $GEN --temperature 0.7
python utils/generate_nli.py $GEN --temperature 1.0

date '+[%H:%M:%S-%d/%m/%y]'