#!/usr/bin/env bash
# Exp 2 (BG — Fig. 4a, Fig. 8a/b, Fig. 13c):
#   Part A: Pure-CPU 11-core NUMA-local latency microbenchmark across
#           alpha in {1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0},
#           B in {1, 8, 16, 32, 64}, L in {32K, 64K, 128K, 256K} (warm L2 + cold control).
#   Part B: End-to-end DeepSeek-V4-Flash accuracy curve across
#           alpha in {1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0} using ZERO-RESTART
#           hot-switch control file on a single Eager server + all-21-layer fidelity logging.
#
# Flags:
#   --cpu-only : run only Part A (pure CPU microbenchmark, no GPUs needed)
#   --gpu-only : run only Part B (end-to-end alpha accuracy curve on GPUs)
#
# Example:
#   MODEL_PATH=/models/DeepSeek-V4-Flash TP_SIZE=8 \
#     bash benchmark/scoutindex_accuracy/scripts/run_exp2_alpha_sweep.sh

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_server.sh"

RUN_CPU=1
RUN_GPU=1
for arg in "$@"; do
  case "${arg}" in
    --cpu-only) RUN_GPU=0 ;;
    --gpu-only) RUN_CPU=0 ;;
    *) echo "[ERROR] Unknown argument: ${arg}" >&2; exit 1 ;;
  esac
done

EXP_DIR="${RESULTS_ROOT}/exp2_alpha_sweep"
mkdir -p "${EXP_DIR}"

if (( RUN_CPU == 1 )); then
  echo "========================================================================"
  echo "[Exp 2A] Pure-CPU 11-core NUMA-local alpha latency sweep"
  echo "========================================================================"
  python3 "${SCRIPT_DIR}/bench_alpha_cpu_latency.py" \
    --threads "${CPU_THREADS}" \
    --numa-node "${NUMA_NODE:-0}" \
    --context-lengths 32768 65536 131072 262144 \
    --batch-sizes 1 8 16 32 64 \
    --alphas 1.0 1.25 1.5 2.0 2.5 3.0 4.0 6.0 8.0 \
    --warmup 5 --iters 20 \
    --measure-cold-control \
    --output "${EXP_DIR}/exp2_cpu_latency.json" \
    --update-json "${DATA_JSON}"
fi

if (( RUN_GPU == 1 )); then
  require_model_path
  echo "========================================================================"
  echo "[Exp 2B] End-to-end DeepSeek-V4-Flash accuracy vs alpha (zero-restart)"
  echo "========================================================================"
  CTRL_FILE="${EXP_DIR}/hot_control.json"
  FID_DIR="${EXP_DIR}/fidelity_alpha_sweep"
  mkdir -p "${FID_DIR}"

  # Start with exact mode initially in control file
  printf '{"mode":"exact","alpha":1.0,"refine_layers":"none","tag":"exact","fidelity_every":8}\n' > "${CTRL_FILE}"

  TARGET_CTX="${EXP2_TARGET_CTX:-131072}"
  RULER_LEN="${EXP2_RULER_LEN:-131072}"
  MAX_SAMPLES="${EXP2_MAX_SAMPLES:-20}"
  CONCURRENCY="${EXP2_CONCURRENCY:-4}"
  # High-sensitivity RULER subset covering Retrieval + Multi-hop + Aggregation + QA
  EXP2_TASKS="${EXP2_RULER_TASKS:-niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2}"
  ALPHAS_GPU="${EXP2_GPU_ALPHAS:-1.0 1.25 1.5 2.0 2.5 3.0 4.0}"

  HISPARSE_512="$(make_hisparse_cfg 512 "${TARGET_CTX}")"

  SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
  SGLANG_INDEX_LAYER_AHEAD=1 \
  SGLANG_DSV4_CPU_INDEXER_AMX=1 \
  SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
  SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
  SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1 \
  SGLANG_DSV4_CPU_INDEXER_THREADS="${CPU_THREADS}" \
  SGLANG_DEBUG_C4_REFINE_CONTROL_FILE="${CTRL_FILE}" \
  SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR="${FID_DIR}" \
  SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY=8 \
  SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS="1.0,1.25,1.5,2.0,2.5,3.0,4.0" \
    start_sglang_server "${EXP_DIR}/server_alpha_sweep.log" "${HISPARSE_512}" --disable-cuda-graph

  # 1) Exact reference on the same server
  # shellcheck disable=SC2086
  python3 "${SCRIPT_DIR}/eval_accuracy_suite.py" \
    --base-url "http://${HOST}:${PORT}" \
    --datasets-dir "${DATASETS_DIR}" \
    --suites ruler \
    --ruler-lengths "${RULER_LEN}" \
    --tasks ${EXP2_TASKS} \
    --max-samples-per-task "${MAX_SAMPLES}" \
    --concurrency "${CONCURRENCY}" \
    --logprobs --top-logprobs 20 \
    --control-file "${CTRL_FILE}" \
    --control-json '{"mode":"exact","alpha":1.0,"refine_layers":"none","tag":"exact","fidelity_every":8}' \
    --tag "exact" \
    --resume \
    --output-dir "${EXP_DIR}/exact_ref"

  # 2) Sweep alpha in {1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0} with ZERO restarts
  for ALPHA in ${ALPHAS_GPU}; do
    TAG="alpha_${ALPHA}"
    if [[ "${ALPHA}" == "1.0" || "${ALPHA}" == "1" ]]; then
      CTRL_JSON="{\"mode\":\"ahead\",\"alpha\":1.0,\"refine_layers\":\"none\",\"tag\":\"${TAG}\",\"fidelity_every\":8}"
    else
      CTRL_JSON="{\"mode\":\"refine\",\"alpha\":${ALPHA},\"refine_layers\":\"all\",\"tag\":\"${TAG}\",\"fidelity_every\":8}"
    fi
    echo "---- [Exp 2B] Evaluating ${TAG} ----"
    # shellcheck disable=SC2086
    python3 "${SCRIPT_DIR}/eval_accuracy_suite.py" \
      --base-url "http://${HOST}:${PORT}" \
      --datasets-dir "${DATASETS_DIR}" \
      --suites ruler \
      --ruler-lengths "${RULER_LEN}" \
      --tasks ${EXP2_TASKS} \
      --max-samples-per-task "${MAX_SAMPLES}" \
      --concurrency "${CONCURRENCY}" \
      --logprobs --top-logprobs 20 \
      --control-file "${CTRL_FILE}" \
      --control-json "${CTRL_JSON}" \
      --ref-predictions-dir "${EXP_DIR}/exact_ref" \
      --tag "${TAG}" \
      --resume \
      --output-dir "${EXP_DIR}/${TAG}"
  done

  stop_sglang_server

  echo "========================================================================"
  echo "[Exp 2] Aggregating alpha sweep curves & updating JSON..."
  echo "========================================================================"
  python3 "${SCRIPT_DIR}/aggregate_fidelity_logs.py" \
    --exp2-dir "${EXP_DIR}" \
    --update-json "${DATA_JSON}"
fi

echo "[Exp 2] COMPLETE -> ${EXP_DIR}"
