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

CV="--input_path data/snli_cv_seed0_pool.pkl --output_path predictions-cv"

echo "== 0-shot baseline, all folds"
python utils/generate_nli.py $CV --instruction basic

echo "== 2 per class, shuffled, 5 demonstration seeds, all folds"
for S in 0 1 2 3 4; do
  python utils/generate_nli.py $CV --k_per_class 2 --demo_order shuffled --demo_seed $S
done

date '+[%H:%M:%S-%d/%m/%y]'