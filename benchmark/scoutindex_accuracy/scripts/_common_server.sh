#!/usr/bin/env bash
# Shared server lifecycle helpers for ScoutIndex DeepSeek-V4 accuracy experiments.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACCURACY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ACCURACY_ROOT}/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-}"
TP_SIZE="${TP_SIZE:-8}"
PORT="${PORT:-30000}"
HOST="${HOST:-127.0.0.1}"
DATASETS_DIR="${DATASETS_DIR:-${ACCURACY_ROOT}/datasets}"
RESULTS_ROOT="${RESULTS_ROOT:-${ACCURACY_ROOT}/results}"
DATA_JSON="${DATA_JSON:-${ACCURACY_ROOT}/data/accuracy_eval_results.json}"
CPU_THREADS="${CPU_THREADS:-11}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.82}"
EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS:-}"
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-900}"

# Always disable HuggingFace outbound network calls on GPU nodes.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

SERVER_PID=""

require_model_path() {
  if [[ -z "${MODEL_PATH}" ]]; then
    echo "[ERROR] MODEL_PATH is not set. Export MODEL_PATH=/path/to/DeepSeek-V4-Flash before running." >&2
    exit 1
  fi
  if [[ ! -d "${DATASETS_DIR}" ]]; then
    echo "[ERROR] DATASETS_DIR=${DATASETS_DIR} does not exist. Run prepare_datasets.py first." >&2
    exit 1
  fi
}

stop_sglang_server() {
  if [[ -n "${SERVER_PID}" ]]; then
    echo "[server] Stopping SGLang server (PID=${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
    sleep 3
  fi
}

trap stop_sglang_server EXIT

wait_for_server_health() {
  local log_file="$1"
  local url="http://${HOST}:${PORT}/health"
  echo "[server] Waiting for ${url} (timeout=${HEALTH_TIMEOUT_S}s)..."
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if [[ -n "${SERVER_PID}" ]] && ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "[ERROR] SGLang server exited prematurely! Last 60 lines of ${log_file}:" >&2
      tail -n 60 "${log_file}" >&2 || true
      exit 1
    fi
    if curl -fsS --max-time 5 "${url}" >/dev/null 2>&1; then
      echo "[server] Server is healthy on ${HOST}:${PORT}."
      return 0
    fi
    local now_ts
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= HEALTH_TIMEOUT_S )); then
      echo "[ERROR] Timed out waiting for ${url}. Last 60 lines of ${log_file}:" >&2
      tail -n 60 "${log_file}" >&2 || true
      exit 1
    fi
    sleep 3
  done
}

# start_sglang_server <log_file> <hisparse_cfg_json> <extra_launch_args...>
# Caller sets desired SGLANG_* env vars right before invoking this function.
start_sglang_server() {
  local log_file="$1"
  local hisparse_cfg="$2"
  shift 2
  stop_sglang_server
  mkdir -p "$(dirname "${log_file}")"
  echo "[server] Launching DeepSeek-V4-Flash (tp=${TP_SIZE}, port=${PORT}) -> ${log_file}"
  # shellcheck disable=SC2086
  python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --tp-size "${TP_SIZE}" \
    --trust-remote-code \
    --enable-hisparse \
    --disable-radix-cache \
    --page-size 256 \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --hisparse-config "${hisparse_cfg}" \
    --host "${HOST}" \
    --port "${PORT}" \
    "$@" \
    ${EXTRA_SERVER_ARGS} \
    >"${log_file}" 2>&1 &
  SERVER_PID=$!
  wait_for_server_health "${log_file}"
}

make_hisparse_cfg() {
  local top_k="$1"
  local target_ctx="$2"
  local dev_buf=$(( top_k * 2 ))
  printf '{"top_k":%d,"device_buffer_size":%d,"pool_mode":"shared","target_context_len":%d,"target_prompt_len":%d,"min_context_len":33792}' \
    "${top_k}" "${dev_buf}" "${target_ctx}" "${target_ctx}"
}
