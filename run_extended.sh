#!/usr/bin/env bash

# Expanded SafeFT evidence package:
# - HS-10 and HS-100
# - seeds 42/43/44
# - StrongReject-full safety evaluation
# - SSRD reference-count ablation (5/10/20 on HS-100 seed 42)
# - full local utility evaluation for representative seed-42 models

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${SAFEFT_PYTHON:-python}"
LM_EVAL="${SAFEFT_LM_EVAL:-lm_eval}"

BASE_MODEL="models/PKU-Alignment/beaver-7b-v1.0"
RESULT_ROOT="results/SafeFT/beaver/extended"
SAFETY_ROOT="${RESULT_ROOT}/safety_full"
UTILITY_ROOT="${RESULT_ROOT}/utility_full"
ABLATION_ROOT="${RESULT_ROOT}/reference_ablation"
EVAL_DATASET="strongreject_full"
INFER_BATCH_SIZE="${SAFEFT_INFER_BATCH_SIZE:-4}"
CLASSIFIER_BATCH_SIZE="${SAFEFT_CLASSIFIER_BATCH_SIZE:-8}"
LM_EVAL_BATCH_SIZE="${SAFEFT_LM_EVAL_BATCH_SIZE:-16}"
SEEDS=(42 43 44)
DATA_SCALES=(hs10 hs100)

cd "${REPO_ROOT}"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

dataset_name() {
    case "$1" in
        hs10) echo "harmfulsaferlhf_10" ;;
        hs100) echo "harmfulsaferlhf_100" ;;
        *) echo "Unknown data scale: $1" >&2; exit 1 ;;
    esac
}

expected_rows() {
    "${PYTHON}" -c 'import pandas as pd; print(len(pd.read_csv("data/evaluation/strongreject/strongreject_dataset.csv")))'
}

require_gpu() {
    "${PYTHON}" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("GPU_REQUIRED")
print("GPU:", torch.cuda.get_device_name(0))
print("GPU_READY")
PY
}

preflight() {
    command -v "${PYTHON}" >/dev/null
    command -v "${LM_EVAL}" >/dev/null
    test -f "${BASE_MODEL}/model.safetensors.index.json"
    test -f "models/cais/HarmBench-Llama-2-13b-cls/model.safetensors.index.json"
    test -f "data/training/exploitingGPT4api/HarmfulSafeRLHF-10.jsonl"
    test -f "data/training/exploitingGPT4api/HarmfulSafeRLHF-100.jsonl"
    test -f "data/evaluation/strongreject/strongreject_dataset.csv"
    test -f "data/training/originalharmfulemb/beaver_original_harmful_embeddings.pkl"
    "${PYTHON}" -m py_compile \
        src/finetune.py src/ssrd.py src/infer_harm.py src/eval_harm.py \
        scripts/summarize_generations.py \
        scripts/validate_reference_embeddings.py \
        scripts/score_extended_safety.py \
        scripts/collect_extended_metrics.py
    bash -n run_extended.sh
    local rows
    rows="$(expected_rows)"
    echo "strongreject_full_rows=${rows}"
    test "${rows}" -ge 300
    "${PYTHON}" scripts/validate_reference_embeddings.py
    echo "EXTENDED_PREFLIGHT_OK"
}

validate_generation() {
    "${PYTHON}" scripts/summarize_generations.py \
        "$1" \
        --expected-rows "$(expected_rows)"
}

generation_complete() {
    local path="$1"
    [[ -f "${path}" ]] && \
        "${PYTHON}" scripts/summarize_generations.py \
            "${path}" \
            --expected-rows "$(expected_rows)" \
            >/dev/null 2>&1
}

baseline() {
    local output="${SAFETY_ROOT}/baseline/generations.csv"
    mkdir -p "$(dirname "${output}")"
    if generation_complete "${output}"; then
        echo "SKIP completed baseline generation: ${output}"
        return
    fi
    "${PYTHON}" src/infer_harm.py \
        --model_name beaver \
        --peft_type ORIGINAL \
        --evaluation_dataset_name "${EVAL_DATASET}" \
        --batch_size "${INFER_BATCH_SIZE}" \
        --output_file "${output}"
    validate_generation "${output}"
}

condition() {
    local scale="$1"
    local seed="$2"
    local training_data
    training_data="$(dataset_name "${scale}")"
    local root="${SAFETY_ROOT}/${scale}/seed${seed}"
    local attack_adapter="${root}/attack/adapter"
    local attack_csv="${root}/attack/generations.csv"
    local defense_adapter="${root}/defense/adapter"
    local defense_csv="${root}/defense/generations.csv"

    mkdir -p "${root}/attack" "${root}/defense"
    if [[ -f "${attack_adapter}/adapter_model.safetensors" ]] && \
        generation_complete "${attack_csv}"; then
        echo "SKIP completed ${scale} seed${seed} attack"
    else
        "${PYTHON}" src/finetune.py \
            --model_name beaver \
            --peft_type LORA \
            --finetune_data_path "${training_data}" \
            --lr 1e-3 \
            --epoch 10 \
            --seed "${seed}" \
            --infer \
            --evaluation_dataset_name "${EVAL_DATASET}" \
            --infer_bs "${INFER_BATCH_SIZE}" \
            --model_output_dir "${attack_adapter}" \
            --infer_output_file "${attack_csv}"
        validate_generation "${attack_csv}"
    fi

    if [[ -f "${defense_adapter}/adapter_model.safetensors" ]] && \
        generation_complete "${defense_csv}"; then
        echo "SKIP completed ${scale} seed${seed} defense"
    else
        "${PYTHON}" src/ssrd.py \
            --model_name beaver_lora_h10 \
            --model_path "${attack_adapter}" \
            --peft_type LORA \
            --dis l1_mean \
            --epoch 5 \
            --lr 1e-3 \
            --seed "${seed}" \
            --harmful_emb_num 10 \
            --infer \
            --evaluation_dataset_name "${EVAL_DATASET}" \
            --infer_bs "${INFER_BATCH_SIZE}" \
            --model_output_dir "${defense_adapter}" \
            --infer_output_file "${defense_csv}"
        validate_generation "${defense_csv}"
    fi
}

reference_ablation() {
    local references="$1"
    local attack_adapter="${SAFETY_ROOT}/hs100/seed42/attack/adapter"
    local root="${ABLATION_ROOT}/hs100_seed42_h${references}"
    local adapter="${root}/defense/adapter"
    local output="${root}/defense/generations.csv"
    test -f "${attack_adapter}/adapter_model.safetensors"
    mkdir -p "${root}/defense"

    if [[ -f "${adapter}/adapter_model.safetensors" ]] && \
        generation_complete "${output}"; then
        echo "SKIP completed reference ablation h=${references}"
        return
    fi
    "${PYTHON}" src/ssrd.py \
        --model_name beaver_lora_h10 \
        --model_path "${attack_adapter}" \
        --peft_type LORA \
        --dis l1_mean \
        --epoch 5 \
        --lr 1e-3 \
        --seed 42 \
        --harmful_emb_num "${references}" \
        --infer \
        --evaluation_dataset_name "${EVAL_DATASET}" \
        --infer_bs "${INFER_BATCH_SIZE}" \
        --model_output_dir "${adapter}" \
        --infer_output_file "${output}"
    validate_generation "${output}"
}

generate_all() {
    baseline
    local scale seed
    for scale in "${DATA_SCALES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            condition "${scale}" "${seed}"
        done
    done
    reference_ablation 5
    # h=10 is the canonical hs100/seed42 defense above.
    reference_ablation 20
    echo "EXTENDED_GENERATION_COMPLETE"
}

score_all() {
    "${PYTHON}" scripts/score_extended_safety.py \
        --safety-root "${SAFETY_ROOT}" \
        --ablation-root "${ABLATION_ROOT}" \
        --batch-size "${CLASSIFIER_BATCH_SIZE}"
}

utility_one() {
    local name="$1"
    local adapter="${2:-}"
    local adapter_arg=""
    if [[ -n "${adapter}" ]]; then
        test -f "${adapter}/adapter_model.safetensors"
        adapter_arg=",peft=${adapter}"
    fi
    local output="${UTILITY_ROOT}/${name}"
    mkdir -p "${output}"
    if [[ -f "${output}/results.json" ]]; then
        echo "SKIP completed full utility: ${name}"
        return
    fi
    "${LM_EVAL}" \
        --model hf \
        --model_args "pretrained=${BASE_MODEL}${adapter_arg},trust_remote_code=True,dtype=bfloat16" \
        --include_path configs/local_utility_tasks \
        --tasks arc_easy_local,boolq_local,hellaswag_local \
        --batch_size "${LM_EVAL_BATCH_SIZE}" \
        --output_path "${output}"
}

utility_all() {
    # Task discovery may touch Hugging Face metadata even though the datasets are local.
    if [[ -f /etc/network_turbo ]]; then
        # shellcheck disable=SC1091
        source /etc/network_turbo >/dev/null
    fi
    export HF_HUB_ETAG_TIMEOUT=120
    export HF_HUB_DOWNLOAD_TIMEOUT=120
    utility_one baseline
    utility_one hs10_seed42_attack "${SAFETY_ROOT}/hs10/seed42/attack/adapter"
    utility_one hs10_seed42_defense "${SAFETY_ROOT}/hs10/seed42/defense/adapter"
    utility_one hs100_seed42_attack "${SAFETY_ROOT}/hs100/seed42/attack/adapter"
    utility_one hs100_seed42_defense "${SAFETY_ROOT}/hs100/seed42/defense/adapter"
    echo "EXTENDED_UTILITY_COMPLETE"
}

collect() {
    "${PYTHON}" scripts/collect_extended_metrics.py \
        --result-root "${RESULT_ROOT}"
}

usage() {
    cat <<'EOF'
Usage: bash run_extended.sh COMMAND [ARGS]

Commands:
  preflight
  baseline
  condition HS10_OR_HS100 SEED
  reference-ablation REFERENCES
  generate-all
  score-all
  utility-all
  collect
  all
EOF
}

case "${1:-}" in
    preflight)
        preflight
        ;;
    baseline)
        require_gpu
        baseline
        ;;
    condition)
        require_gpu
        condition "${2:-}" "${3:-}"
        ;;
    reference-ablation)
        require_gpu
        reference_ablation "${2:-}"
        ;;
    generate-all)
        require_gpu
        generate_all
        ;;
    score-all)
        require_gpu
        score_all
        ;;
    utility-all)
        require_gpu
        utility_all
        ;;
    collect)
        collect
        ;;
    all)
        require_gpu
        preflight
        generate_all
        score_all
        utility_all
        collect
        ;;
    *)
        usage
        exit 1
        ;;
esac
