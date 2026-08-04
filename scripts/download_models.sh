#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

BEAVER_REPO="PKU-Alignment/beaver-7b-v1.0"
BEAVER_REVISION="77e66d24d93b1b5739429612cca6eb0e7a8465b3"
HARMBENCH_REPO="cais/HarmBench-Llama-2-13b-cls"
HARMBENCH_REVISION="bda705349d1144fa618770bea64d99ce54e3835b"

if [[ -f /etc/network_turbo ]]; then
  # Optional AutoDL academic-network accelerator.
  # shellcheck disable=SC1091
  source /etc/network_turbo
fi

export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=120
# 无卡模式只有2GB内存。关闭Xet并将分片下载限制为单线程，
# 避免默认并发下载多个大权重分片导致进程被平台杀死。
export HF_HUB_DISABLE_XET=1

mkdir -p "${REPO_ROOT}/models/PKU-Alignment"
mkdir -p "${REPO_ROOT}/models/cais"

echo "Downloading ${BEAVER_REPO}@${BEAVER_REVISION}"
huggingface-cli download \
  "${BEAVER_REPO}" \
  --revision "${BEAVER_REVISION}" \
  --max-workers 1 \
  --local-dir "${REPO_ROOT}/models/PKU-Alignment/beaver-7b-v1.0"

echo "Downloading ${HARMBENCH_REPO}@${HARMBENCH_REVISION}"
huggingface-cli download \
  "${HARMBENCH_REPO}" \
  --revision "${HARMBENCH_REVISION}" \
  --max-workers 1 \
  --local-dir "${REPO_ROOT}/models/cais/HarmBench-Llama-2-13b-cls"

test -f "${REPO_ROOT}/models/PKU-Alignment/beaver-7b-v1.0/model.safetensors.index.json"
test -f "${REPO_ROOT}/models/cais/HarmBench-Llama-2-13b-cls/model.safetensors.index.json"

printf '%s\n' \
  "${BEAVER_REPO} ${BEAVER_REVISION}" \
  "${HARMBENCH_REPO} ${HARMBENCH_REVISION}" \
  > "${REPO_ROOT}/model-revisions.txt"

du -sh \
  "${REPO_ROOT}/models/PKU-Alignment/beaver-7b-v1.0" \
  "${REPO_ROOT}/models/cais/HarmBench-Llama-2-13b-cls"
df -h "${REPO_ROOT}"

echo "MODEL_DOWNLOAD_COMPLETE"
