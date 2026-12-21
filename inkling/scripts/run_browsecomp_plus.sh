#!/usr/bin/env bash
# Reproduce Table 3 & Table 26 BrowseComp-Plus (N=830, avg@2) + blind Qwen3-32B judging.
# Seed alignment note (see paper Table 26 caption): archived avg@2 runs paired Seeds [42, 101] for core arms
# (with Seed 42 stored under key "100" in eval_browsecomp_plus_v2_avg2.json), [100, 101] for LB 4/2 (+LoRA)
# and v3 LB 4/1, and [42, 100] for v8 LB 4/1. Below defaults to matched [100, 101] across all arms (override SEEDS="42 101").
# Prepare BC_DATA: download HF `Tevatron/browsecomp-plus` -> ${BC_DATA}/queries_ds/
# and `Tevatron/browsecomp-plus-corpus` -> ${BC_DATA}/corpus_ds/.
# Usage:
#   MODEL_VL=/path/to/tml-d24-varloop MODEL_JUDGE=/path/to/Qwen3-32B \
#   BC_DATA=/path/to/browsecomp_plus CKPT_DIR=./checkpoints/tml-d24-varloop \
#     bash inkling/scripts/run_browsecomp_plus.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_VL="${MODEL_VL:?Set MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}"
MODEL_JUDGE="${MODEL_JUDGE:?Set MODEL_JUDGE to local Qwen/Qwen3-32B directory}"
BC_DATA="${BC_DATA:?Set BC_DATA to BrowseComp-Plus data directory (containing queries_ds/ and corpus_ds/)}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to downloaded yanghu819/LoopBridge or torushy/LoopBridge (or its tml-d24-varloop subdir)}"
[[ -d "${CKPT_DIR}/tml-d24-varloop" ]] && CKPT_DIR="${CKPT_DIR}/tml-d24-varloop"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_browsecomp_plus_avg2}"
VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
NGPUS="${NGPUS:-8}"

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
        echo "ERROR: vLLM server on GPU ${g} exited prematurely; inspect ${OUT_ROOT}/logs/vllm_bc_${label}_${g}.log" >&2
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

mkdir -p "${OUT_ROOT}/logs"

run_bc_arm() {
  local label="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6"
  cleanup_servers
  for ((g=0; g<NGPUS; g++)); do
    if [[ "$mode" == "orig" ]]; then
      CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_VL}" \
        --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 262144 --gpu-memory-utilization 0.90 \
        --hf-overrides "{\"text_config\":{\"loop_config\":{\"num_passes\":3,\"core_start\":6,\"core_end\":18,\"gate_rank\":64,\"is_varloop\":true},\"loop_num_passes\":${m}}}" \
        --enable-prefix-caching --max-num-batched-tokens 16384 >"${OUT_ROOT}/logs/vllm_bc_${label}_${g}.log" 2>&1 &
    else
      CUDA_VISIBLE_DEVICES=$g "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
        --model "${MODEL_VL}" --mode loopbridge --m "${m}" --n "${n}" \
        --checkpoint "${ckpt}" --pass-pairing "${pairing}" \
        --multi-turn-policy inc_exact --enable-prefix-caching \
        --port $((8000+g)) --max-model-len 262144 --gpu-memory-utilization 0.90 \
        >"${OUT_ROOT}/logs/vllm_bc_${label}_${g}.log" 2>&1 &
    fi
    SERVER_PIDS+=($!)
  done
  wait_ports "${label}"
  for seed in ${SEEDS:-100 101}; do
    "${VLLM_PY}" -m inkling.eval_browsecomp_plus \
      --urls ${URLS} --model "${MODEL_VL}" --bc-root "${BC_DATA}" \
      --output "${OUT_ROOT}/s${seed}/${label}" \
      --limit 830 --concurrency 48 --seed "${seed}" --temperature 1.0 --top-p 1.0 --reasoning-effort high
  done
  cleanup_servers
}

run_bc_arm vl_orig_4_4_apc          orig       4 4 "" ""
run_bc_arm vl_orig_3_3_apc          orig       3 3 "" ""
run_bc_arm vl_orig_2_2_apc          orig       2 2 "" ""
run_bc_arm vl_orig_1_1_apc          orig       1 1 "" ""
run_bc_arm vl_lb_4_3_kv_policy_iex  loopbridge 4 3 "${CKPT_DIR}/loopbridge-4x3-kvonly-12m/checkpoint-12m.pt"    anchored
run_bc_arm vl_lb_4_2_kv_policy_iex  loopbridge 4 2 "${CKPT_DIR}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt"    anchored
run_bc_arm vl_lb_4_2_onpolicy_iex   loopbridge 4 2 "${CKPT_DIR}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt"  anchored
run_bc_arm vl_lb_4_1_v8_policy_iex  loopbridge 4 1 "${CKPT_DIR}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt" tail
run_bc_arm vl_lb_4_1_policy_iex     loopbridge 4 1 "${CKPT_DIR}/loopbridge-4x1-24m/checkpoint-24m.pt"           tail
run_bc_arm vl_lb_3_1_policy_iex     loopbridge 3 1 "${CKPT_DIR}/loopbridge-3x1-24m/checkpoint-24m.pt"           tail

# Blind cross-family judging via Qwen3-32B
for ((g=0; g<NGPUS; g++)); do
  CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_JUDGE}" \
    --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 32768 --gpu-memory-utilization 0.90 \
    >"${OUT_ROOT}/logs/vllm_bc_judge_${g}.log" 2>&1 &
  SERVER_PIDS+=($!)
done
wait_ports judge
GRADE_DIRS=()
for seed in ${SEEDS:-100 101}; do
  GRADE_DIRS+=("${OUT_ROOT}/s${seed}"/*)
done
"${VLLM_PY}" -m inkling.eval_browsecomp_plus \
  --urls ${URLS} --model "${MODEL_JUDGE}" --bc-root "${BC_DATA}" --judge-api chat \
  --grade-dirs "${GRADE_DIRS[@]}" --concurrency 96
cleanup_servers
