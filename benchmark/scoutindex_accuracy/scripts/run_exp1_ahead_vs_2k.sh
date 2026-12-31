#!/usr/bin/env bash
# Exp 1 (BG — Fig. 4a/b & §3.2):
#   Compare layer-ahead top-k (alpha=1) vs two-stage top-2k->k (alpha=2) vs Exact GPU
#   on BOTH per-layer index fidelity (all 21 CSA layers) AND end-to-end output accuracy
#   (plus token exact-match rate & next-token KL divergence vs Exact GPU).
#
# Optional flag:
#   --also-test-direct-2k-attn : also run a 4th configuration feeding direct top-2k (1024)
#                                into GPU FlashMLA attention (to verify 2x attention bandwidth
#                                vs two-stage 2k->k CPU refinement).
#
# Example:
#   MODEL_PATH=/models/DeepSeek-V4-Flash TP_SIZE=8 \
#     bash benchmark/scoutindex_accuracy/scripts/run_exp1_ahead_vs_2k.sh

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_server.sh"

ALSO_DIRECT_2K=0
for arg in "$@"; do
  case "${arg}" in
    --also-test-direct-2k-attn) ALSO_DIRECT_2K=1 ;;
    *) echo "[ERROR] Unknown argument: ${arg}" >&2; exit 1 ;;
  esac
done

require_model_path

EXP_DIR="${RESULTS_ROOT}/exp1_ahead_vs_2k"
mkdir -p "${EXP_DIR}"

RULER_LEN="${EXP1_RULER_LEN:-131072}"
RULER_TASKS_EXP1="${EXP1_RULER_TASKS:-niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2}"
LB_TASKS_EXP1="${EXP1_LONGBENCH_TASKS:-qasper hotpotqa 2wikimqa musique multi_news passage_retrieval_en}"
MAX_SAMPLES="${EXP1_MAX_SAMPLES:-25}"
CONCURRENCY="${EXP1_CONCURRENCY:-4}"
FIDELITY_EVERY="${EXP1_FIDELITY_EVERY:-8}"
TARGET_CTX="${EXP1_TARGET_CTX:-131072}"

HISPARSE_512="$(make_hisparse_cfg 512 "${TARGET_CTX}")"

run_eval_subset() {
  local tag="$1"
  local out_dir="$2"
  local ref_dir="${3:-}"
  local extra_args=()
  if [[ -n "${ref_dir}" ]]; then
    extra_args+=(--ref-predictions-dir "${ref_dir}")
  fi
  # shellcheck disable=SC2086
  python3 "${SCRIPT_DIR}/eval_accuracy_suite.py" \
    --base-url "http://${HOST}:${PORT}" \
    --datasets-dir "${DATASETS_DIR}" \
    --suites ruler \
    --ruler-lengths "${RULER_LEN}" \
    --tasks ${RULER_TASKS_EXP1} \
    --max-samples-per-task "${MAX_SAMPLES}" \
    --concurrency "${CONCURRENCY}" \
    --logprobs --top-logprobs 20 \
    --tag "${tag}" \
    --resume \
    --output-dir "${out_dir}/ruler_${RULER_LEN}" \
    "${extra_args[@]}"

  # shellcheck disable=SC2086
  python3 "${SCRIPT_DIR}/eval_accuracy_suite.py" \
    --base-url "http://${HOST}:${PORT}" \
    --datasets-dir "${DATASETS_DIR}" \
    --suites longbench \
    --tasks ${LB_TASKS_EXP1} \
    --max-samples-per-task "${MAX_SAMPLES}" \
    --concurrency "${CONCURRENCY}" \
    --logprobs --top-logprobs 20 \
    --tag "${tag}" \
    --resume \
    --output-dir "${out_dir}/longbench" \
    "${extra_args[@]}"
}

echo "========================================================================"
echo "[Exp 1.1] Exact GPU Baseline (Teacher-Forced all-21-layer shadow fidelity)"
echo "========================================================================"
FID_EXACT="${EXP_DIR}/fidelity_exact_teacher_forced"
mkdir -p "${FID_EXACT}"
SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1 \
SGLANG_INDEX_LAYER_AHEAD=0 \
SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR="${FID_EXACT}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY="${FIDELITY_EVERY}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS="1.0,1.25,1.5,2.0,2.5,3.0,4.0" \
  start_sglang_server "${EXP_DIR}/server_exact_gpu.log" "${HISPARSE_512}" --disable-cuda-graph

run_eval_subset "exact_gpu" "${EXP_DIR}/exact_gpu"
stop_sglang_server

echo "========================================================================"
echo "[Exp 1.2] Layer-Ahead Top-K Only (alpha=1.0, Closed-Loop fidelity)"
echo "========================================================================"
FID_AHEAD="${EXP_DIR}/fidelity_ahead_alpha1"
mkdir -p "${FID_AHEAD}"
SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
SGLANG_INDEX_LAYER_AHEAD=1 \
SGLANG_DSV4_C4_REFINE_ALPHA=1.0 \
SGLANG_DSV4_C4_REFINE_LAYERS=none \
SGLANG_DSV4_CPU_INDEXER_AMX=1 \
SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1 \
SGLANG_DSV4_CPU_INDEXER_THREADS="${CPU_THREADS}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR="${FID_AHEAD}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY="${FIDELITY_EVERY}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS="1.0,1.25,1.5,2.0,2.5,3.0,4.0" \
  start_sglang_server "${EXP_DIR}/server_ahead_alpha1.log" "${HISPARSE_512}" --disable-cuda-graph

run_eval_subset "ahead_alpha1" "${EXP_DIR}/ahead_alpha1" "${EXP_DIR}/exact_gpu"
stop_sglang_server

echo "========================================================================"
echo "[Exp 1.3] Two-Stage Top-2K -> Exact K Refinement (alpha=2.0, all 20 CSA)"
echo "========================================================================"
FID_REF2="${EXP_DIR}/fidelity_refine_alpha2"
mkdir -p "${FID_REF2}"
SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
SGLANG_INDEX_LAYER_AHEAD=1 \
SGLANG_DSV4_C4_REFINE_ALPHA=2.0 \
SGLANG_DSV4_C4_REFINE_LAYERS=all \
SGLANG_DSV4_CPU_INDEXER_AMX=1 \
SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1 \
SGLANG_DSV4_CPU_INDEXER_THREADS="${CPU_THREADS}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR="${FID_REF2}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY="${FIDELITY_EVERY}" \
SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS="1.0,1.25,1.5,2.0,2.5,3.0,4.0" \
  start_sglang_server "${EXP_DIR}/server_refine_alpha2.log" "${HISPARSE_512}" --disable-cuda-graph

run_eval_subset "refine_alpha2" "${EXP_DIR}/refine_alpha2" "${EXP_DIR}/exact_gpu"
stop_sglang_server

if (( ALSO_DIRECT_2K == 1 )); then
  echo "========================================================================"
  echo "[Exp 1.4 Optional] Direct Layer-Ahead Top-2K (1024) GPU Attention"
  echo "========================================================================"
  HISPARSE_1024="$(make_hisparse_cfg 1024 "${TARGET_CTX}")"
  SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
  SGLANG_INDEX_LAYER_AHEAD=1 \
  SGLANG_DSV4_C4_REFINE_ALPHA=1.0 \
  SGLANG_DSV4_C4_REFINE_LAYERS=none \
  SGLANG_DSV4_CPU_INDEXER_AMX=1 \
  SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
  SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
  SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1 \
  SGLANG_DSV4_CPU_INDEXER_THREADS="${CPU_THREADS}" \
    start_sglang_server "${EXP_DIR}/server_direct_2k_attn.log" "${HISPARSE_1024}" --disable-cuda-graph

  run_eval_subset "direct_2k_attn" "${EXP_DIR}/direct_2k_attn" "${EXP_DIR}/exact_gpu"
  stop_sglang_server
fi

echo "========================================================================"
echo "[Exp 1] Aggregating per-layer fidelity logs & updating JSON..."
echo "========================================================================"
python3 "${SCRIPT_DIR}/aggregate_fidelity_logs.py" \
  --exp1-dir "${EXP_DIR}" \
  --update-json "${DATA_JSON}"

echo "[Exp 1] COMPLETE -> ${EXP_DIR}"
