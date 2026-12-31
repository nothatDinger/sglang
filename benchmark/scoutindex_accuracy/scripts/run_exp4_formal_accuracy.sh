#!/usr/bin/env bash
# Exp 4 (Formal Evaluation — Paper §7.2 Tables 5–7 & Fig. 9):
#   Production single-main CUDA Graph (`in_graph`) evaluation across ALL 40 tasks:
#     - L-Eval (13 open-ended tasks)
#     - LongBench (14 non-overlapping tasks)
#     - RULER (13 tasks x {16K, 32K, 64K, 128K, 256K})
#
#   Compares:
#     1. Exact GPU Indexer Baseline (SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1)
#     2. ScoutIndex Full All-Sparse-Layer High-Precision (alpha=2.0, all 20 offloaded CSA,
#        in_graph single CUDA Graph + AMX + AVX-512 Top-K + Batch + NUMA Pinning)
#     3. ScoutIndex Ahead-Only (alpha=1.0, on RULER 16K–256K for Fig. 9a/b/c comparison)
#
# Optional flags:
#   --skip-exact      : reuse existing Exact GPU results in results/exp4_formal_accuracy/exact_gpu
#   --skip-ahead-only : skip Ahead-Only RULER ablation curve
#   --ruler-only      : run only RULER 16K–256K
#
# Example:
#   MODEL_PATH=/models/DeepSeek-V4-Flash TP_SIZE=8 \
#     bash benchmark/scoutindex_accuracy/scripts/run_exp4_formal_accuracy.sh

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_server.sh"

SKIP_EXACT=0
SKIP_AHEAD=0
RULER_ONLY=0
for arg in "$@"; do
  case "${arg}" in
    --skip-exact) SKIP_EXACT=1 ;;
    --skip-ahead-only) SKIP_AHEAD=1 ;;
    --ruler-only) RULER_ONLY=1 ;;
    *) echo "[ERROR] Unknown argument: ${arg}" >&2; exit 1 ;;
  esac
done

require_model_path

EXP_DIR="${RESULTS_ROOT}/exp4_formal_accuracy"
mkdir -p "${EXP_DIR}"

TARGET_CTX="${EXP4_TARGET_CTX:-262144}"
RULER_LENS="${EXP4_RULER_LENGTHS:-16384 32768 65536 131072 262144}"
CONCURRENCY="${EXP4_CONCURRENCY:-8}"
CUDA_GRAPH_BS="${EXP4_CUDA_GRAPH_BS:-1 2 4 8 16}"
HISPARSE_512="$(make_hisparse_cfg 512 "${TARGET_CTX}")"

run_formal_suites() {
  local tag="$1"
  local out_dir="$2"
  local suites_list="$3"
  local ref_dir="${4:-}"
  local extra_args=()
  if [[ -n "${ref_dir}" ]]; then
    extra_args+=(--ref-predictions-dir "${ref_dir}")
  fi
  # shellcheck disable=SC2086
  python3 "${SCRIPT_DIR}/eval_accuracy_suite.py" \
    --base-url "http://${HOST}:${PORT}" \
    --datasets-dir "${DATASETS_DIR}" \
    --suites ${suites_list} \
    --ruler-lengths ${RULER_LENS} \
    --concurrency "${CONCURRENCY}" \
    --tag "${tag}" \
    --resume \
    --output-dir "${out_dir}" \
    "${extra_args[@]}"
}

ALL_SUITES="leval longbench ruler"
if (( RULER_ONLY == 1 )); then
  ALL_SUITES="ruler"
fi

if (( SKIP_EXACT == 0 )); then
  echo "========================================================================"
  echo "[Exp 4.1] Formal Exact GPU Indexer Baseline (40 tasks, CUDA Graph)"
  echo "========================================================================"
  # shellcheck disable=SC2086
  SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=1 \
  SGLANG_INDEX_LAYER_AHEAD=0 \
    start_sglang_server "${EXP_DIR}/server_exact_gpu.log" "${HISPARSE_512}" \
      --cuda-graph-bs ${CUDA_GRAPH_BS}

  run_formal_suites "formal_exact_gpu" "${EXP_DIR}/exact_gpu" "${ALL_SUITES}"
  stop_sglang_server
fi

echo "========================================================================"
echo "[Exp 4.2] ScoutIndex Full All-Sparse-Layer High-Precision (alpha=2.0, in_graph)"
echo "========================================================================"
# shellcheck disable=SC2086
SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
SGLANG_INDEX_LAYER_AHEAD=1 \
SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph \
SGLANG_DSV4_C4_COMPACT_TAIL=1 \
SGLANG_DSV4_C4_REFINE_ALPHA=2.0 \
SGLANG_DSV4_C4_REFINE_LAYERS=all \
SGLANG_DSV4_CPU_INDEXER_AMX=1 \
SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1 \
SGLANG_DSV4_CPU_INDEXER_THREADS="${CPU_THREADS}" \
  start_sglang_server "${EXP_DIR}/server_scoutindex_refine_all.log" "${HISPARSE_512}" \
    --cuda-graph-bs ${CUDA_GRAPH_BS}

run_formal_suites \
  "formal_scoutindex_refine_all" \
  "${EXP_DIR}/scoutindex_refine_all" \
  "${ALL_SUITES}" \
  "${EXP_DIR}/exact_gpu"
stop_sglang_server

if (( SKIP_AHEAD == 0 )); then
  echo "========================================================================"
  echo "[Exp 4.3] ScoutIndex Ahead-Only Ablation (alpha=1.0, in_graph, RULER 16K–256K)"
  echo "========================================================================"
  # shellcheck disable=SC2086
  SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD=0 \
  SGLANG_INDEX_LAYER_AHEAD=1 \
  SGLANG_DSV4_C4_INDEX_GRAPH_MODE=in_graph \
  SGLANG_DSV4_C4_COMPACT_TAIL=1 \
  SGLANG_DSV4_C4_REFINE_ALPHA=1.0 \
  SGLANG_DSV4_C4_REFINE_LAYERS=none \
  SGLANG_DSV4_CPU_INDEXER_AMX=1 \
  SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK=1 \
  SGLANG_DSV4_CPU_INDEXER_BATCH=1 \
  SGLANG_DSV4_CPU_INDEXER_PIN_CORES=1 \
  SGLANG_DSV4_CPU_INDEXER_THREADS="${CPU_THREADS}" \
    start_sglang_server "${EXP_DIR}/server_scoutindex_ahead_only.log" "${HISPARSE_512}" \
      --cuda-graph-bs ${CUDA_GRAPH_BS}

  run_formal_suites \
    "formal_scoutindex_ahead_only" \
    "${EXP_DIR}/scoutindex_ahead_only" \
    "ruler" \
    "${EXP_DIR}/exact_gpu"
  stop_sglang_server
fi

echo "========================================================================"
echo "[Exp 4] Aggregating 40-task formal results & generating figures/LaTeX tables"
echo "========================================================================"
python3 "${SCRIPT_DIR}/aggregate_fidelity_logs.py" \
  --exp4-dir "${EXP_DIR}" \
  --update-json "${DATA_JSON}"

python3 "${SCRIPT_DIR}/plot_accuracy_figures.py" \
  --input-json "${DATA_JSON}" \
  --output-dir "${ACCURACY_ROOT}/figures" \
  --latex-dir "${ACCURACY_ROOT}/latex_snippets"

echo "[Exp 4] COMPLETE -> ${EXP_DIR}"
