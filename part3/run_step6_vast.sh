#!/bin/bash
# Project 3, Step 6 — paraphrase robustness (vast.ai, no SLURM).
# Run from part3/:  cd ~/nlp2proj/part3 && bash run_step6_vast.sh
# Builds a meaning-filtered paraphrase set (back-translation + DeBERTa-MNLI filter), then measures
# each system's flip rate / consistency. Reuses the final adapters from Step 5.

set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p results_p3/step6
pip install -q sentencepiece sacremoses >/dev/null 2>&1 || true   # MarianMT back-translation deps
python -c "from nli3 import paraphrase, step6; print('nli3 Step-6 imports OK')"
STEP0=data/step0_data.pkl

# 1) build the paraphrase set: 200 pairs/class from fold-0 val, premise & hypothesis paraphrased
#    separately, kept only if an EXTERNAL NLI model says meaning is preserved both ways.
PARA=results_p3/step6/paraset_backtranslation.json
[ -f "$PARA" ] || python -m nli3.paraphrase --step0 $STEP0 --paraphraser backtranslation --per_class 200 --out results_p3/step6
# optional second, independent paraphraser (DIPPER, 11B — heavy download + slow; uncomment if time):
# python -m nli3.paraphrase --step0 $STEP0 --paraphraser dipper --per_class 200 --out results_p3/step6

# 2) flip rate / consistency per system (zero-shot calibrated for Qwen, + LoRA)
for M in qwen-3b qwen-0.5b llama-3b; do
  CAL=""; [ "$M" != "llama-3b" ] && CAL="--calibrate"
  ADP=lora-models/${M}-s0-f0-r16-lr0.0002-completion-seed0/adapter
  echo "=====  paraphrase eval: $M  ====="
  ( set -e
    python -m nli3.step6 --paraset $PARA --model $M $CAL            --batch_size 48 --out results_p3/step6
    [ -d "$ADP" ] && python -m nli3.step6 --paraset $PARA --model $M --adapter $ADP --batch_size 48 --out results_p3/step6
  ) || echo "!!! $M step6 failed — continuing"
done
echo "ALL DONE.  results in results_p3/step6"
