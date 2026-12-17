#!/usr/bin/env bash
# Reproduce Table 3 & Table 27 external Qwen3-235B tau2-bench avg@4 (278 tasks x 4 seeds = 1,112 ep/arm).
# GPUs 6-7 host Qwen3-235B-A22B-Instruct-2507-FP8 (TP=2) user simulator & NL judge; GPUs 0-5 serve agent.
# Requires editable tau2-bench (`git clone https://github.com/sierra-research/tau2-bench.git && pip install -e ./tau2-bench`)
# or `export TAU2_DATA_DIR=/path/to/tau2-bench/data`.
# Usage:
#   MODEL_VL=/path/to/tml-d24-varloop MODEL_USER_235B=/path/to/Qwen3-235B-A22B-Instruct-2507-FP8 \
#   CKPT_DIR=./checkpoints/tml-d24-varloop bash inkling/scripts/run_tau2_qwen235b.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_VL="${MODEL_VL:?Set MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}"
MODEL_USER_235B="${MODEL_USER_235B:?Set MODEL_USER_235B to local Qwen3-235B-A22B-Instruct-2507-FP8 directory}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to downloaded yanghu819/LoopBridge or torushy/LoopBridge (or its tml-d24-varloop subdir)}"
[[ -d "${CKPT_DIR}/tml-d24-varloop" ]] && CKPT_DIR="${CKPT_DIR}/tml-d24-varloop"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_tau2_bench_qwen235b}"
VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"

AGENT_URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005"
USER_URL="http://127.0.0.1:8006"

USER_PID=""
AGENT_PIDS=()
cleanup_agents() {
  for pid in "${AGENT_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  if (( ${#AGENT_PIDS[@]} )); then
    wait "${AGENT_PIDS[@]}" 2>/dev/null || true
  fi
  AGENT_PIDS=()
  sleep 2
}
cleanup_all() {
  cleanup_agents
  if [[ -n "${USER_PID}" ]]; then
    kill "${USER_PID}" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}
trap cleanup_all EXIT

mkdir -p "${OUT_ROOT}/logs"

# Launch external frontier user simulator & NL judge on GPUs 6-7
CUDA_VISIBLE_DEVICES=6,7 "${VLLM_BIN}" serve "${MODEL_USER_235B}" \
  --tensor-parallel-size 2 --port 8006 --max-model-len 65536 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes \
  >"${OUT_ROOT}/logs/vllm_tau2_user_235b.log" 2>&1 &
USER_PID=$!
deadline=$((SECONDS + 900))
until curl -sf "${USER_URL}/health" >/dev/null 2>&1; do
  if ! kill -0 "${USER_PID}" 2>/dev/null; then
    echo "ERROR: Qwen3-235B user simulator exited prematurely; inspect ${OUT_ROOT}/logs/vllm_tau2_user_235b.log" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "ERROR: timed out waiting for ${USER_URL}/health" >&2
    exit 1
  fi
  sleep 3
done

run_tau2_arm() {
  local label="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6"
  cleanup_agents
  for g in 0 1 2 3 4 5; do
    if [[ "$mode" == "orig" ]]; then
      CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_VL}" \
        --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.88 \
        --hf-overrides "{\"text_config\":{\"loop_config\":{\"num_passes\":3,\"core_start\":6,\"core_end\":18,\"gate_rank\":64,\"is_varloop\":true},\"loop_num_passes\":${m}}}" \
        --enable-prefix-caching --max-num-batched-tokens 16384 >"${OUT_ROOT}/logs/vllm_tau2_${label}_${g}.log" 2>&1 &
    else
      CUDA_VISIBLE_DEVICES=$g "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
        --model "${MODEL_VL}" --mode loopbridge --m "${m}" --n "${n}" \
        --checkpoint "${ckpt}" --pass-pairing "${pairing}" \
        --multi-turn-policy inc_exact --enable-prefix-caching \
        --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.88 \
        >"${OUT_ROOT}/logs/vllm_tau2_${label}_${g}.log" 2>&1 &
    fi
    AGENT_PIDS+=($!)
  done
  local agent_deadline=$((SECONDS + 600))
  for g in 0 1 2 3 4 5; do
    until curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; do
      if ! kill -0 "${AGENT_PIDS[$g]}" 2>/dev/null; then
        echo "ERROR: agent vLLM on GPU ${g} exited prematurely; inspect ${OUT_ROOT}/logs/vllm_tau2_${label}_${g}.log" >&2
        exit 1
      fi
      if (( SECONDS >= agent_deadline )); then
        echo "ERROR: timed out waiting for http://127.0.0.1:$((8000+g))/health" >&2
        exit 1
      fi
      sleep 2
    done
  done
  for s in 300 301 302 303; do
    "${VLLM_PY}" -m inkling.eval_tau2_bench \
      --agent-urls ${AGENT_URLS} --agent-model "${MODEL_VL}" \
      --user-backend openai --user-url "${USER_URL}" --user-model "${MODEL_USER_235B}" \
      --domains airline retail telecom --split base --max-steps 200 \
      --concurrency 18 --seed "${s}" --temperature 1.0 --top-p 1.0 --reasoning-effort high \
      --output "${OUT_ROOT}/${label}_s${s}"
  done
  cleanup_agents
}

run_tau2_thinkfast_arm() {
  local label="$1" n="$2" ckpt="$3" pairing="$4"
  cleanup_agents
  # GPUs 0-2: shallow Think-Fast LoopBridge 4/n; GPUs 3-5: deep Act-Deep Original 4/4
  for g in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$g "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
      --model "${MODEL_VL}" --mode loopbridge --m 4 --n "${n}" \
      --checkpoint "${ckpt}" --pass-pairing "${pairing}" \
      --multi-turn-policy inc_exact --enable-prefix-caching \
      --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.88 \
      >"${OUT_ROOT}/logs/vllm_tau2_${label}_fast_${g}.log" 2>&1 &
    AGENT_PIDS+=($!)
  done
  for g in 3 4 5; do
    CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_VL}" \
      --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.88 \
      --hf-overrides '{"text_config":{"loop_config":{"num_passes":3,"core_start":6,"core_end":18,"gate_rank":64,"is_varloop":true},"loop_num_passes":4}}' \
      --enable-prefix-caching --max-num-batched-tokens 16384 >"${OUT_ROOT}/logs/vllm_tau2_${label}_act_${g}.log" 2>&1 &
    AGENT_PIDS+=($!)
  done
  local agent_deadline=$((SECONDS + 600))
  for g in 0 1 2 3 4 5; do
    until curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; do
      if ! kill -0 "${AGENT_PIDS[$g]}" 2>/dev/null; then
        echo "ERROR: Think-Fast vLLM on GPU ${g} exited prematurely; inspect ${OUT_ROOT}/logs/" >&2
        exit 1
      fi
      if (( SECONDS >= agent_deadline )); then
        echo "ERROR: timed out waiting for http://127.0.0.1:$((8000+g))/health" >&2
        exit 1
      fi
      sleep 2
    done
  done
  for s in 300 301 302 303; do
    "${VLLM_PY}" -m inkling.eval_tau2_bench \
      --agent-urls http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 \
      --act-urls   http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 \
      --agent-model "${MODEL_VL}" \
      --user-backend openai --user-url "${USER_URL}" --user-model "${MODEL_USER_235B}" \
      --domains airline retail telecom --split base --max-steps 200 \
      --concurrency 18 --seed "${s}" --temperature 1.0 --top-p 1.0 --reasoning-effort high \
      --output "${OUT_ROOT}/${label}_s${s}"
  done
  cleanup_agents
}

run_tau2_arm vl_orig_4_4_apc          orig       4 4 "" ""
run_tau2_arm vl_orig_3_3_apc          orig       3 3 "" ""
run_tau2_arm vl_orig_2_2_apc          orig       2 2 "" ""
run_tau2_arm vl_orig_1_1_apc          orig       1 1 "" ""
run_tau2_arm vl_lb_4_3_kv_policy_iex  loopbridge 4 3 "${CKPT_DIR}/loopbridge-4x3-kvonly-12m/checkpoint-12m.pt"    anchored
run_tau2_arm vl_lb_4_2_kv_policy_iex  loopbridge 4 2 "${CKPT_DIR}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt"    anchored
run_tau2_arm vl_lb_4_2_onpolicy_iex   loopbridge 4 2 "${CKPT_DIR}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt"  anchored
run_tau2_arm vl_lb_4_1_v8_policy_iex  loopbridge 4 1 "${CKPT_DIR}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt" tail
run_tau2_arm vl_lb_4_1_policy_iex     loopbridge 4 1 "${CKPT_DIR}/loopbridge-4x1-24m/checkpoint-24m.pt"           tail
run_tau2_arm vl_lb_3_1_policy_iex     loopbridge 3 1 "${CKPT_DIR}/loopbridge-3x1-24m/checkpoint-24m.pt"           tail
run_tau2_arm vl_lb_5_3_kv_policy_iex  loopbridge 5 3 "${CKPT_DIR}/loopbridge-5x3-kvonly-12m/checkpoint-12m.pt"    anchored
run_tau2_thinkfast_arm vl_tf_4_2_act_4_4 2 "${CKPT_DIR}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt"    anchored
run_tau2_thinkfast_arm vl_tf_4_1_act_4_4 1 "${CKPT_DIR}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt" tail
