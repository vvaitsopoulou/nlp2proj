#!/bin/bash
#SBATCH --job-name=p3-step1
#SBATCH --partition=gpu_a100          
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=logs/step1_%j.out
# #SBATCH --account=<your-course-account>   # add if the job is rejected for a missing/invalid account

# Project 3, Step 1 on Snellius. Submit from ~/p3/part3:
#     cd ~/p3/part3 && mkdir -p logs && sbatch run_step1.sh
# Needs only: nli3/, data/step0_data.pkl, this script. (The Project 2 repo is NOT needed.)

set -e
cd "$SLURM_SUBMIT_DIR"                 # run from the directory you submitted from (part3/)

# --- environment -----------------------------------------------------------------------------
# The libraries were installed with `pip install --user` (into ~/.local for system Python 3.9),
# NOT into a venv. So reload the same module and use python3; do NOT activate a venv.
module load 2024
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu'))"

export STEP0=data/step0_data.pkl
MODELS="qwen-0.5b qwen-3b llama-3b"   # remove llama-3b if you have not accepted its licence on HF yet

# --- model table: params + exact rendered prompt per model (a gated model is skipped) --------
python3 - "$STEP0" $MODELS <<'PY'
import json, sys
from pathlib import Path
from nli3.data import load_step0
from nli3.prompts import PromptConfig, build_messages, unpack
from nli3.models import load_model, load_tokenizer, save_rendered, REGISTRY, versions
step0_path, models = sys.argv[1], sys.argv[2:]
data = load_step0(step0_path); p0, h0, _ = unpack(data["screen"][0]); cfg = PromptConfig()
out = Path("results_p3/step1"); out.mkdir(parents=True, exist_ok=True); info = {}
for key in models:
    try:
        tok = load_tokenizer(key); model = load_model(key)
        n = sum(p.numel() for p in model.parameters())
        rec = save_rendered(tok, build_messages(p0, h0, cfg), out / f"rendered_{key}.json", extra={"model": key})
        info[key] = {"hf_id": REGISTRY.get(key, key), "params": int(n), "params_B": round(n/1e9, 3),
                     "anchor_prompt_tokens": rec["n_tokens"]}
        del model
        print(f"{key}: {n/1e9:.3f}B params, {rec['n_tokens']} prompt tokens")
    except Exception as e:
        print(f"SKIP {key}: {type(e).__name__}: {str(e)[:160]}")
(out / "model_info.json").write_text(json.dumps({"models": info, "versions": versions()}, indent=2))
PY

# --- per-model experiments (one model failing does NOT stop the others) -----------------------
for M in $MODELS; do
  echo "=========================  $M  ========================="
  (
    set -e
    python3 -m nli3.predict --step0 $STEP0 --model $M --split working_set --batch_size 64 --out predictions
    python3 -m nli3.predict --step0 $STEP0 --model $M --split screen      --batch_size 64 --out predictions
    python3 -m nli3.framing  --step0 $STEP0 --model $M --split screen      --batch_size 64 --out results_p3/framing
    python3 -m nli3.contamination --step0 $STEP0 --model $M --split dev         --n 200 --batch_size 32 --out results_p3/contamination
    python3 -m nli3.contamination --step0 $STEP0 --model $M --split working_set --n 200 --batch_size 32 --out results_p3/contamination
  ) || echo "!!! $M failed — continuing with the next model"
done
echo "ALL DONE. Copy back:  predictions/  results_p3/"