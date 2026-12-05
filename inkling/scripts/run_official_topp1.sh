#!/usr/bin/env bash
# Reproduce Table 1 & Table 11 official uncapped top_p=1.0, T=1.0, avg@4 single-turn evaluation
# (3 uncapped official splits: GPQA Diamond 198, GraphWalks BFS 256K 100, MRCR v2 8-needle 256K-512K 100).
# Usage:
#   MODEL_VL=/path/to/tml-d24-varloop DATA_EVAL=./eval_official_exact CKPT_DIR=./checkpoints/tml-d24-varloop \
#     bash inkling/scripts/run_official_topp1.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_VL="${MODEL_VL:?Set MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}"
DATA_EVAL="${DATA_EVAL:?Set DATA_EVAL to eval_official_exact directory}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to downloaded yanghu819/LoopBridge or torushy/LoopBridge (or its tml-d24-varloop subdir)}"
[[ -d "${CKPT_DIR}/tml-d24-varloop" ]] && CKPT_DIR="${CKPT_DIR}/tml-d24-varloop"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_official_align_topp1}"
VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
NGPUS="${NGPUS:-8}"
SEED="${SEED:-42}"
MAX_TOKENS_MAP="gpqa_diamond_high=131072,graphwalks_bfs_256k=196608,mrcr_8n_256k_512k=131072"
BENCHES="gpqa_diamond_high graphwalks_bfs_256k mrcr_8n_256k_512k"

URLS=""
for ((g=0; g<NGPUS; g++)); do URLS="${URLS} http://127.0.0.1:$((8000+g))"; done

SERVER_PIDS=()
cleanup_servers() {
  for pid in "${SERVER_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  SERVER_PIDS=()
  sleep 2
}
trap cleanup_servers EXIT

wait_ports() {
  local label="$1"
  local deadline=$((SECONDS + 600))
  for ((g=0; g<NGPUS; g++)); do
    until curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; do
      if ! kill -0 "${SERVER_PIDS[$g]}" 2>/dev/null; then
        echo "ERROR: vLLM server on GPU ${g} exited prematurely; inspect ${OUT_ROOT}/logs/vllm_${label}_${g}.log" >&2
        exit 1
      fi
      if (( SECONDS >= deadline )); then
        echo "ERROR: timed out waiting for http://127.0.0.1:$((8000+g))/health" >&2
        exit 1
      fi
      sleep 2
    done
  done
}

eval_arm() {
  local label="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6"
  cleanup_servers
  mkdir -p "${OUT_ROOT}/${label}" "${OUT_ROOT}/logs"
  for ((g=0; g<NGPUS; g++)); do
    if [[ "$mode" == "orig" ]]; then
      CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_VL}" \
        --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 1048576 --gpu-memory-utilization 0.94 \
        --hf-overrides "{\"text_config\":{\"loop_config\":{\"num_passes\":3,\"core_start\":6,\"core_end\":18,\"gate_rank\":64,\"is_varloop\":true},\"loop_num_passes\":${m}}}" \
        --no-enable-prefix-caching --max-num-batched-tokens 16384 >"${OUT_ROOT}/logs/vllm_${label}_${g}.log" 2>&1 &
    else
      local extra=()
      [[ -n "${ckpt}" ]] && extra+=(--checkpoint "${ckpt}")
      CUDA_VISIBLE_DEVICES=$g "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
        --model "${MODEL_VL}" --mode "${mode}" --m "${m}" --n "${n}" \
        "${extra[@]}" --pass-pairing "${pairing}" \
        --port $((8000+g)) --max-model-len 1048576 --gpu-memory-utilization 0.94 \
        >"${OUT_ROOT}/logs/vllm_${label}_${g}.log" 2>&1 &
    fi
    SERVER_PIDS+=($!)
  done
  wait_ports "${label}"
  "${VLLM_PY}" -m inkling.eval_vllm \
    --urls ${URLS} --model "${MODEL_VL}" --data "${DATA_EVAL}" --output "${OUT_ROOT}/${label}" \
    --benches ${BENCHES} --n-samples 4 --temperature 1.0 --top-p 1.0 --seed "${SEED}" \
    --max-new-tokens-map "${MAX_TOKENS_MAP}" --concurrency 32
  cleanup_servers
}

eval_arm vl_orig_5_5         orig          5 5 ""                                                      ""
eval_arm vl_orig_4_4         orig          4 4 ""                                                      ""
eval_arm vl_orig_3_3         orig          3 3 ""                                                      ""
eval_arm vl_orig_2_2         orig          2 2 ""                                                      ""
eval_arm vl_orig_1_1         orig          1 1 ""                                                      ""
eval_arm vl_tf_4_3_anchored  training_free 4 3 ""                                                      anchored
eval_arm vl_lb_4_3_kv        loopbridge    4 3 "${CKPT_DIR}/loopbridge-4x3-kvonly-12m/checkpoint-12m.pt"     anchored
eval_arm vl_lb_4_3_v8_vonly  loopbridge    4 3 "${CKPT_DIR}/loopbridge-4x3-v8-vonly-24m/checkpoint-24m.pt"   anchored
eval_arm vl_lb_4_3_onpolicy  loopbridge    4 3 "${CKPT_DIR}/loopbridge-4x3-onpolicy-12m/checkpoint-12m.pt"   anchored
eval_arm vl_lb_5_3_kv        loopbridge    5 3 "${CKPT_DIR}/loopbridge-5x3-kvonly-12m/checkpoint-12m.pt"     anchored
eval_arm vl_lb_4_2_kv        loopbridge    4 2 "${CKPT_DIR}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt"     anchored
eval_arm vl_lb_4_2_onpolicy  loopbridge    4 2 "${CKPT_DIR}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt"   anchored
eval_arm vl_lb_4_2_v7_vonly  loopbridge    4 2 "${CKPT_DIR}/loopbridge-4x2-v7-vonly-32m/checkpoint-32m.pt"   anchored
eval_arm vl_lb_4_1_v8_hybrid loopbridge    4 1 "${CKPT_DIR}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt"  tail
eval_arm vl_lb_4_1           loopbridge    4 1 "${CKPT_DIR}/loopbridge-4x1-24m/checkpoint-24m.pt"            tail
eval_arm vl_lb_3_1           loopbridge    3 1 "${CKPT_DIR}/loopbridge-3x1-24m/checkpoint-24m.pt"            tail
