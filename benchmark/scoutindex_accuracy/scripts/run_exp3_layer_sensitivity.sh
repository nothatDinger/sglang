#!/usr/bin/env bash
# Exp 3 (BG — Fig. 4b, §5.3, Fig. 9c, Fig. 12c):
#   Per-layer sensitivity attribution across ALL 20 offloaded sparse CSA layers
#   (csa:1 .. csa:20; csa:0 stays exact) + Selective Gating verification!
#
# Runs on ONE persistent Eager DeepSeek-V4-Flash server using zero-restart
# hot-switching (SGLANG_DEBUG_C4_REFINE_CONTROL_FILE):
#   1. Exact reference (with top-20 logprobs)
#   2. Ahead-only baseline (alpha=1 on all 20 offloaded CSA layers)
#   3. Leave-One-In (LOI) sweep: refine ONLY layer csa:m (m=1..20) with alpha=2,
#      recording per-layer index overlap uplift, task score uplift, token exact-match
#      rate, and next-token logprob KL reduction vs Exact GPU.
#   4. Optional Leave-One-Out (LOO) sweep (--include-loo): refine all EXCEPT csa:m.
#   5. All-20-layer high-precision (alpha=2 on all offloaded CSA layers).
#   6. Automatic composite sensitivity ranking -> Selective Gating verification
#      (top-K sensitive layers, K in {6, 8, 10}) on the same server!
#
# Example:
#   MODEL_PATH=/models/DeepSeek-V4-Flash TP_SIZE=8 \
#     bash benchmark/scoutindex_accuracy/scripts/run_exp3_layer_sensitivity.sh [--include-loo]

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_server.sh"

INCLUDE_LOO=0
for arg in "$@"; do
  case "${arg}" in
    --include-loo) INCLUDE_LOO=1 ;;
    *) echo "[ERROR] Unknown argument: ${arg}" >&2; exit 1 ;;
  esac
done

require_model_path

EXP_DIR="${RESULTS_ROOT}/exp3_layer_sensitivity"
CTRL_FILE="${EXP_DIR}/hot_control.json"
FID_DIR="${EXP_DIR}/fidelity_logs"
mkdir -p "${EXP_DIR}" "${FID_DIR}"

TARGET_CTX="${EXP3_TARGET_CTX:-131072}"
RULER_LEN="${EXP3_RULER_LEN:-131072}"
# Focused high-sensitivity diagnostic suite (~100-150 samples total -> ~2 min per layer)
EXP3_TASKS="${EXP3_RULER_TASKS:-niah_multikey_3 vt cwe qa_2}"
MAX_SAMPLES="${EXP3_MAX_SAMPLES:-20}"
CONCURRENCY="${EXP3_CONCURRENCY:-4}"
NUM_OFFLOADED_CSA="${EXP3_NUM_OFFLOADED_CSA:-20}"
SELECTIVE_COUNTS="${EXP3_SELECTIVE_COUNTS:-6 8 10}"

printf '{"mode":"exact","alpha":1.0,"refine_layers":"none","tag":"exact","fidelity_every":4}\n' > "${CTRL_FILE}"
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
SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY=4 \
SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS="1.0,1.5,2.0,3.0" \
  start_sglang_server "${EXP_DIR}/server_sensitivity.log" "${HISPARSE_512}" --disable-cuda-graph

run_point() {
  local tag="$1"
  local ctrl_json="$2"
  local out_sub="$3"
  local ref_dir="${4:-}"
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
    --tasks ${EXP3_TASKS} \
    --max-samples-per-task "${MAX_SAMPLES}" \
    --concurrency "${CONCURRENCY}" \
    --logprobs --top-logprobs 20 \
    --control-file "${CTRL_FILE}" \
    --control-json "${ctrl_json}" \
    --tag "${tag}" \
    --resume \
    --output-dir "${out_sub}" \
    "${extra_args[@]}"
}

echo "========================================================================"
echo "[Exp 3.1] Exact reference & Ahead-only baseline"
echo "========================================================================"
run_point "exact" \
  '{"mode":"exact","alpha":1.0,"refine_layers":"none","tag":"exact","fidelity_every":4}' \
  "${EXP_DIR}/exact_ref"

run_point "ahead_all" \
  '{"mode":"ahead","alpha":1.0,"refine_layers":"none","tag":"ahead_all","fidelity_every":4}' \
  "${EXP_DIR}/ahead_all" \
  "${EXP_DIR}/exact_ref"

echo "========================================================================"
echo "[Exp 3.2] Leave-One-In (LOI) single-layer high-precision attribution (csa:1..${NUM_OFFLOADED_CSA})"
echo "========================================================================"
for CSA_IDX in $(seq 1 "${NUM_OFFLOADED_CSA}"); do
  TAG="loi_csa_${CSA_IDX}"
  echo "---- [Exp 3.2] LOI ${TAG} (refine ONLY csa:${CSA_IDX} with alpha=2.0) ----"
  run_point "${TAG}" \
    "{\"mode\":\"refine\",\"alpha\":2.0,\"refine_layers\":\"csa:${CSA_IDX}\",\"tag\":\"${TAG}\",\"fidelity_every\":4}" \
    "${EXP_DIR}/loi/${TAG}" \
    "${EXP_DIR}/exact_ref"
done

if (( INCLUDE_LOO == 1 )); then
  echo "========================================================================"
  echo "[Exp 3.3 Optional] Leave-One-Out (LOO) attribution (drop ONLY csa:1..${NUM_OFFLOADED_CSA})"
  echo "========================================================================"
  for DROP_IDX in $(seq 1 "${NUM_OFFLOADED_CSA}"); do
    KEEP_LIST=""
    for j in $(seq 1 "${NUM_OFFLOADED_CSA}"); do
      if (( j != DROP_IDX )); then
        KEEP_LIST="${KEEP_LIST:+${KEEP_LIST},}${j}"
      fi
    done
    TAG="loo_drop_csa_${DROP_IDX}"
    echo "---- [Exp 3.3] LOO ${TAG} ----"
    run_point "${TAG}" \
      "{\"mode\":\"refine\",\"alpha\":2.0,\"refine_layers\":\"csa:${KEEP_LIST}\",\"tag\":\"${TAG}\",\"fidelity_every\":4}" \
      "${EXP_DIR}/loo/${TAG}" \
      "${EXP_DIR}/exact_ref"
  done
fi

echo "========================================================================"
echo "[Exp 3.4] Full All-Sparse-Layer High-Precision reference (alpha=2.0, all)"
echo "========================================================================"
run_point "refine_all" \
  '{"mode":"refine","alpha":2.0,"refine_layers":"all","tag":"refine_all","fidelity_every":4}' \
  "${EXP_DIR}/refine_all" \
  "${EXP_DIR}/exact_ref"

echo "========================================================================"
echo "[Exp 3.5] Computing sensitivity ranking & running Selective Gating verification"
echo "========================================================================"
python3 "${SCRIPT_DIR}/aggregate_fidelity_logs.py" \
  --exp3-dir "${EXP_DIR}" \
  --emit-ranking-json "${EXP_DIR}/sensitivity_ranking.json"

for TOP_M in ${SELECTIVE_COUNTS}; do
  SPEC="$(python3 -c "import json; d=json.load(open('${EXP_DIR}/sensitivity_ranking.json')); print(d['recommended_specs'].get('${TOP_M}', ''))")"
  if [[ -n "${SPEC}" ]]; then
    TAG="selective_top${TOP_M}"
    echo "---- [Exp 3.5] Verifying Selective Gating ${TAG}: ${SPEC} ----"
    run_point "${TAG}" \
      "{\"mode\":\"refine\",\"alpha\":2.0,\"refine_layers\":\"${SPEC}\",\"tag\":\"${TAG}\",\"fidelity_every\":8}" \
      "${EXP_DIR}/selective/${TAG}" \
      "${EXP_DIR}/exact_ref"
  fi
done

stop_sglang_server

echo "========================================================================"
echo "[Exp 3] Final aggregation & JSON update"
echo "========================================================================"
python3 "${SCRIPT_DIR}/aggregate_fidelity_logs.py" \
  --exp3-dir "${EXP_DIR}" \
  --update-json "${DATA_JSON}"

echo "[Exp 3] COMPLETE -> ${EXP_DIR}"
