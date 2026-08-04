#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="${SAFEFT_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG_DIR="${SAFEFT_LOG_DIR:-${REPO_ROOT}/logs}"
LOG_FILE="${LOG_DIR}/beaver-extended.log"
PID_FILE="${LOG_DIR}/beaver-extended.pid"

mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"
export SAFEFT_INFER_BATCH_SIZE="${SAFEFT_INFER_BATCH_SIZE:-8}"

if [[ -f "${PID_FILE}" ]]; then
    old_pid="$(cat "${PID_FILE}")"
    if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
        echo "Extended experiment is already running: PID=${old_pid}"
        exit 0
    fi
fi

nohup bash run_extended.sh all >>"${LOG_FILE}" 2>&1 &
pid="$!"
echo "${pid}" >"${PID_FILE}"
echo "EXTENDED_PID=${pid}"
echo "EXTENDED_LOG=${LOG_FILE}"
