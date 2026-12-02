#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

# Submit from part3/sasha:  cd part3/sasha && sbatch jobs/generate-0-shot.sh
# all paths below are relative to that folder
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct"
INPUT_ID_PATH="data/cross_validation_sets.pkl"
OUTPUT_ID_PATH="predictions"

echo "Activating environment"
#Add the path to the virtual environment you have created
source ${HOME}/nlp1/.venv/bin/activate

echo "Executing python script"
#Generating the in-distribution predictions
python3 utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" \
  --batch_size 64

date '+[%H:%M:%S-%d/%m/%y]'
