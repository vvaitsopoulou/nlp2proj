#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME=${HOME}/lucy/nlp1-student
INSTRUCTION="basic"
MODEL_NAME="qwen-0.5b-instruct"
INPUT_ID_PATH="part3/data/snli_screen.pkl"
OUTPUT_ID_PATH="part3/predictions-nli"

echo "Activating environment"
#Add the path to the virtual environment you have created
source "${PROJECT_HOME}/.venv/bin/activate"

echo "Executing python script"
#Generating the in-distribution predictions
python part3/utils/generate_nli.py \
  --model_name "${MODEL_NAME}" \
  --instruction "${INSTRUCTION}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" \
  --folds 0 --max_examples 200

date '+[%H:%M:%S-%d/%m/%y]'
