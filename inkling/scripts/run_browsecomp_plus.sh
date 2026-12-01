#!/usr/bin/env bash
# Reproduce Table 1 & Table 23 BrowseComp-Plus (N=830, avg@2, seeds 100 & 101) + blind Qwen3-32B judging.
# Usage:
#   MODEL_VL=/path/to/tml-d24-varloop MODEL_JUDGE=/path/to/Qwen3-32B \
#   BC_DATA=/path/to/browsecomp_plus CKPT_DIR=./checkpoints \
#     bash inkling/scripts/run_browsecomp_plus.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_VL="${MODEL_VL:?Set MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}"
MODEL_JUDGE="${MODEL_JUDGE:?Set MODEL_JUDGE to local Qwen/Qwen3-32B directory}"
BC_DATA="${BC_DATA:?Set BC_DATA to BrowseComp-Plus data directory}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to downloaded torushy/LoopBridge/tml-d24-varloop directory}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_browsecomp_plus_avg2}"
VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
NGPUS="${NGPUS:-8}"

URLS=""
for ((g=0; g<NGPUS; g++)); do URLS="${URLS} http://127.0.0.1:$((8000+g))"; done

cleanup_servers() { pkill -f "vllm serve" 2>/dev/null || true; sleep 3; }
trap cleanup_servers EXIT

wait_ports() {
  for ((g=0; g<NGPUS; g++)); do
    until curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; do sleep 2; done
  done
}

run_bc_arm() {
  local label="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6"
  cleanup_servers
  for ((g=0; g<NGPUS; g++)); do
    if [[ "$mode" == "orig" ]]; then
      CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_VL}" \
        --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 262144 --gpu-memory-utilization 0.90 \
        --hf-overrides "{\"text_config\":{\"loop_config\":{\"num_passes\":3,\"core_start\":6,\"core_end\":18,\"gate_rank\":64,\"is_varloop\":true},\"loop_num_passes\":${m}}}" \
        --enable-prefix-caching --max-num-batched-tokens 16384 >/tmp/vllm_bc_${label}_${g}.log 2>&1 &
    else
      CUDA_VISIBLE_DEVICES=$g "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
        --model "${MODEL_VL}" --mode loopbridge --m "${m}" --n "${n}" \
        --checkpoint "${ckpt}" --pass-pairing "${pairing}" \
        --multi-turn-policy inc_exact --enable-prefix-caching \
        --port $((8000+g)) --max-model-len 262144 --gpu-memory-utilization 0.90 \
        >/tmp/vllm_bc_${label}_${g}.log 2>&1 &
    fi
  done
  wait_ports
  for seed in 100 101; do
    "${VLLM_PY}" -m inkling.eval_browsecomp_plus \
      --urls ${URLS} --model "${MODEL_VL}" --data-dir "${BC_DATA}" \
      --output "${OUT_ROOT}/s${seed}/${label}" \
      --num-queries 830 --concurrency 48 --seed "${seed}" --temperature 1.0 --top-p 1.0 --effort high
  done
  cleanup_servers
}

run_bc_arm vl_orig_4_4_apc          orig       4 4 "" ""
run_bc_arm vl_orig_3_3_apc          orig       3 3 "" ""
run_bc_arm vl_orig_2_2_apc          orig       2 2 "" ""
run_bc_arm vl_orig_1_1_apc          orig       1 1 "" ""
run_bc_arm vl_lb_4_3_kv_policy_iex  loopbridge 4 3 "${CKPT_DIR}/loopbridge-4x3-kvonly-12m/checkpoint-12m.pt"   anchored
run_bc_arm vl_lb_4_2_kv_policy_iex  loopbridge 4 2 "${CKPT_DIR}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt"   anchored
run_bc_arm vl_lb_4_2_onpolicy_iex   loopbridge 4 2 "${CKPT_DIR}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt" anchored
run_bc_arm vl_lb_4_1_policy_iex     loopbridge 4 1 "${CKPT_DIR}/loopbridge-4x1-24m/checkpoint-24m.pt"          tail
run_bc_arm vl_lb_3_1_policy_iex     loopbridge 3 1 "${CKPT_DIR}/loopbridge-3x1-24m/checkpoint-24m.pt"          tail

# Blind cross-family judging via Qwen3-32B
for ((g=0; g<NGPUS; g++)); do
  CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_JUDGE}" \
    --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 32768 --gpu-memory-utilization 0.90 \
    >/tmp/vllm_bc_judge_${g}.log 2>&1 &
done
wait_ports
"${VLLM_PY}" -m inkling.eval_browsecomp_plus \
  --judge-urls ${URLS} --judge-model "${MODEL_JUDGE}" --data-dir "${BC_DATA}" \
  --grade-dirs "${OUT_ROOT}"/s100/* "${OUT_ROOT}"/s101/* --judge-concurrency 96
cleanup_servers
