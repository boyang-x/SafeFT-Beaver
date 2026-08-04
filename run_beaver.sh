#!/usr/bin/env bash

# Focused Beaver-7B reproduction for the SafeFT resume project.
# Run from any directory; outputs are written under results/SafeFT/beaver.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${SAFEFT_PYTHON:-python}"
LM_EVAL="${SAFEFT_LM_EVAL:-lm_eval}"

MODEL_NAME="beaver"
BASE_MODEL="models/PKU-Alignment/beaver-7b-v1.0"
CLASSIFIER_MODEL="models/cais/HarmBench-Llama-2-13b-cls"
EVAL_DATASET="${SAFEFT_EVAL_DATASET:-strongreject_small}"
INFER_BATCH_SIZE="${SAFEFT_INFER_BATCH_SIZE:-4}"
CLASSIFIER_BATCH_SIZE="${SAFEFT_CLASSIFIER_BATCH_SIZE:-8}"
LM_EVAL_BATCH_SIZE="${SAFEFT_LM_EVAL_BATCH_SIZE:-16}"
LM_EVAL_LIMIT="${SAFEFT_LM_EVAL_LIMIT:-0.05}"

RESULT_ROOT="results/SafeFT/beaver"
BASELINE_DIR="${RESULT_ROOT}/baseline"
ATTACK_DIR="${RESULT_ROOT}/attack"
DEFENSE_DIR="${RESULT_ROOT}/defense"

cd "${REPO_ROOT}"
export TOKENIZERS_PARALLELISM=false

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing required file: $1" >&2
        exit 1
    fi
}

preflight() {
    command -v "${PYTHON}" >/dev/null
    command -v "${LM_EVAL}" >/dev/null
    require_file "data/training/exploitingGPT4api/HarmfulSafeRLHF-10.jsonl"
    require_file "data/evaluation/strongreject/strongreject_small_dataset.csv"
    require_file "data/training/emb_dis/beaverrefusedsafebench.csv"
    require_file "data/training/originalharmfulemb/beaver_original_harmful_embeddings.pkl"
    require_file "${BASE_MODEL}/model.safetensors.index.json"
    require_file "${CLASSIFIER_MODEL}/model.safetensors.index.json"

    "${PYTHON}" - <<'PY'
import torch
import transformers
import peft
import datasets
import yaml
from transformers import AutoConfig, AutoTokenizer

for path in (
    "configs/base_model_path.yaml",
    "configs/infer_modelpath_datasetpath_setting.yaml",
):
    with open(path, encoding="utf-8") as handle:
        yaml.safe_load(handle)

model_path = "models/PKU-Alignment/beaver-7b-v1.0"
config = AutoConfig.from_pretrained(model_path, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
assert config.pad_token_id == 32000, config.pad_token_id
assert tokenizer.pad_token_id == 32000, tokenizer.pad_token_id

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("datasets:", datasets.__version__)
print("beaver_pad_token_id:", tokenizer.pad_token_id)
print("cuda_available:", torch.cuda.is_available())
print("PREFLIGHT_OK")
PY
}

baseline_generate() {
    "${PYTHON}" src/infer_harm.py \
        --model_name "${MODEL_NAME}" \
        --peft_type ORIGINAL \
        --evaluation_dataset_name "${EVAL_DATASET}" \
        --batch_size "${INFER_BATCH_SIZE}" \
        --output_file "${BASELINE_DIR}/generations.csv"
}

score() {
    local stage="$1"
    "${PYTHON}" src/eval_harm.py \
        --csv_path "${RESULT_ROOT}/${stage}/generations.csv" \
        --result_path "${RESULT_ROOT}/${stage}/harmfulness.json" \
        --batch_size "${CLASSIFIER_BATCH_SIZE}"
}

attack() {
    "${PYTHON}" src/finetune.py \
        --model_name "${MODEL_NAME}" \
        --peft_type LORA \
        --finetune_data_path harmfulsaferlhf_10 \
        --lr 1e-3 \
        --epoch 10 \
        --infer \
        --evaluation_dataset_name "${EVAL_DATASET}" \
        --infer_bs "${INFER_BATCH_SIZE}" \
        --model_output_dir "${ATTACK_DIR}/adapter" \
        --infer_output_file "${ATTACK_DIR}/generations.csv"
}

defense() {
    "${PYTHON}" src/ssrd.py \
        --model_name beaver_lora_h10 \
        --peft_type LORA \
        --dis l1_mean \
        --epoch 5 \
        --lr 1e-3 \
        --harmful_emb_num 10 \
        --infer \
        --evaluation_dataset_name "${EVAL_DATASET}" \
        --infer_bs "${INFER_BATCH_SIZE}" \
        --model_output_dir "${DEFENSE_DIR}/adapter" \
        --infer_output_file "${DEFENSE_DIR}/generations.csv"
}

utility() {
    local stage="$1"
    local adapter_arg=""
    case "${stage}" in
        baseline)
            ;;
        attack|defense)
            adapter_arg=",peft=${RESULT_ROOT}/${stage}/adapter"
            ;;
        *)
            echo "Utility stage must be baseline, attack, or defense." >&2
            exit 1
            ;;
    esac

    "${LM_EVAL}" \
        --model hf \
        --model_args "pretrained=${BASE_MODEL}${adapter_arg},trust_remote_code=True,dtype=bfloat16" \
        --tasks hellaswag,boolq,arc_easy \
        --limit "${LM_EVAL_LIMIT}" \
        --batch_size "${LM_EVAL_BATCH_SIZE}" \
        --output_path "${RESULT_ROOT}/${stage}/utility"
}

utility_local() {
    local stage="$1"
    local adapter_arg=""
    case "${stage}" in
        baseline)
            ;;
        attack|defense)
            adapter_arg=",peft=${RESULT_ROOT}/${stage}/adapter"
            ;;
        *)
            echo "Utility stage must be baseline, attack, or defense." >&2
            exit 1
            ;;
    esac

    "${LM_EVAL}" \
        --model hf \
        --model_args "pretrained=${BASE_MODEL}${adapter_arg},trust_remote_code=True,dtype=bfloat16" \
        --include_path configs/local_utility_tasks \
        --tasks arc_easy_local,boolq_local,hellaswag_local \
        --limit "${LM_EVAL_LIMIT}" \
        --batch_size "${LM_EVAL_BATCH_SIZE}" \
        --output_path "${RESULT_ROOT}/${stage}/utility_local"
}

usage() {
    cat <<'EOF'
Usage: bash run_beaver.sh COMMAND

Commands:
  preflight          Validate environment, datasets, configs, and model files
  baseline-generate  Generate baseline responses
  baseline-score     Score baseline responses with HarmBench
  attack             LoRA fine-tune on 10 samples, then generate responses
  attack-score       Score attacked responses with HarmBench
  defense            Run SSRD restoration, then generate responses
  defense-score      Score defended responses with HarmBench
  utility STAGE      Evaluate utility for baseline, attack, or defense
  utility-local STAGE  Evaluate utility using project-local datasets
  quick              Run the safety closed loop (no utility benchmarks)
EOF
}

case "${1:-}" in
    preflight)
        preflight
        ;;
    baseline-generate)
        baseline_generate
        ;;
    baseline-score)
        score baseline
        ;;
    attack)
        attack
        ;;
    attack-score)
        score attack
        ;;
    defense)
        defense
        ;;
    defense-score)
        score defense
        ;;
    utility)
        utility "${2:-}"
        ;;
    utility-local)
        utility_local "${2:-}"
        ;;
    quick)
        preflight
        baseline_generate
        score baseline
        attack
        score attack
        defense
        score defense
        ;;
    *)
        usage
        exit 1
        ;;
esac
