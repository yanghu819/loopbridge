#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true
export PYTHONPATH=/dev/shm/inkling/code
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /dev/shm/inkling/eval_bfcl_v4_full /dev/shm/inkling/vllm_logs /dev/shm/inkling/logs

# Wait cleanly for run_a1_tau2_avg4.sh to exit (zero idle gap, zero overlap)
if [ -n "${WAIT_PID:-}" ]; then
  echo "[$(date +%H:%M:%S)] Waiting for PID ${WAIT_PID} (tau2 avg@4) to finish..."
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 3
  done
  echo "[$(date +%H:%M:%S)] PID ${WAIT_PID} finished — launching audit-clean BFCL v4 full 4-split immediately!"
fi

M_VL="/dev/shm/inkling/model_varloop"
M_MINI="/dev/shm/inkling/model"
URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"
VLLM_PY="/dev/shm/vllm-venv/bin/python"
PIDS=()

wait_gpus_empty() {
  for p in "${PIDS[@]:-}"; do
    kill -9 "$p" 2>/dev/null || true
  done
  PIDS=()
  for g in 0 1 2 3 4 5 6 7; do
    for p in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " "); do
      kill -9 "$p" 2>/dev/null || true
    done
  done
  for _ in $(seq 1 40); do
    local maxu=0
    for g in 0 1 2 3 4 5 6 7; do
      local u
      u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")
      [ "${u:-0}" -gt "$maxu" ] && maxu="$u"
    done
    if [ "$maxu" -lt 500 ]; then return 0; fi
    sleep 2
  done
}

wait_ports() {
  local label="$1"
  for g in 0 1 2 3 4 5 6 7; do
    local port=$((8000 + g))
    for _ in $(seq 1 240); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        echo "[$(date +%H:%M:%S)] bfclv2_${label} GPU ${g} READY"
        break
      fi
      sleep 2
    done
    curl -sf "http://127.0.0.1:${port}/health" >/dev/null
  done
}

run_bfcl_arm() {
  local model="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6" policy="$7" apc="$8" label="$9"
  local out_dir="/dev/shm/inkling/eval_bfcl_v4_full/${label}"
  local all_done=1
  for sp in multi_turn_base multi_turn_long_context multi_turn_miss_func multi_turn_miss_param; do
    if [ ! -f "${out_dir}/${sp}.jsonl" ] || [ "$(wc -l < "${out_dir}/${sp}.jsonl" || echo 0)" -lt 200 ]; then
      all_done=0
    fi
  done
  if [ "$all_done" -eq 1 ]; then
    echo "[$(date +%H:%M:%S)] SKIP BFCL v4 FULL 4-SPLIT (800/800): ${label}"
    return 0
  fi

  echo "[$(date +%H:%M:%S)] === BFCL v4 FULL 4-SPLIT (800 tasks, T=0.001, max_steps=20, effort=high, APC=${apc}): ${label} ==="
  wait_gpus_empty
  local extra=()
  [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
  [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
  [ -n "$policy" ] && extra+=(--multi-turn-policy "$policy")
  [ "$apc" = "1" ] && extra+=(--enable-prefix-caching)
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_PY" -m inkling.vllm_loopbridge serve \
      --model "$model" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
      --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.92 \
      > "/dev/shm/inkling/vllm_logs/bfclv2_${label}_gpu${g}.log" 2>&1 &
    PIDS+=($!)
  done
  wait_ports "$label"

  "$VLLM_PY" -u -m inkling.eval_bfcl_multiturn \
    --urls $URLS --model "$model" --bfcl-root /dev/shm/inkling/bfcl_v4 \
    --output "$out_dir" \
    --splits multi_turn_base multi_turn_long_context multi_turn_miss_func multi_turn_miss_param \
    --reasoning-effort high --max-tokens-per-step 8192 --max-steps-per-turn 20 \
    --max-context-tokens 131072 --n-samples 1 --concurrency 32 \
    --temperature 0.001 --top-p 1.0 --seed 42

  {
    for g in 0 1 2 3 4 5 6 7; do
      echo "=== GPU $g ==="
      curl -sf "http://127.0.0.1:$((8000+g))/metrics" | grep -E "prefix_cache_(hits|queries)_total" || true
    done
  } > "${out_dir}/vllm_apc_metrics.txt"
  wait_gpus_empty
}

# Official Native Baselines (ALL 8 GPUs, APC ON, T=0.001, max_steps=20, 4 splits = 800 tasks)
run_bfcl_arm "$M_VL"   training_free 4 4 "" "" reprefill 1 vl_orig_4_4_apc
run_bfcl_arm "$M_VL"   training_free 3 3 "" "" reprefill 1 vl_orig_3_3_apc
run_bfcl_arm "$M_VL"   training_free 2 2 "" "" reprefill 1 vl_orig_2_2_apc
run_bfcl_arm "$M_VL"   training_free 1 1 "" "" reprefill 1 vl_orig_1_1_apc
run_bfcl_arm "$M_MINI" training_free 3 3 "" "" reprefill 1 mini_orig_3_3_apc

# Flagship LoopBridge Pareto Frontier (Policy I-exact, APC ON)
run_bfcl_arm "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_2_kv_policy_iex
run_bfcl_arm "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored inc_exact 1 vl_univ_3_2_policy_iex
run_bfcl_arm "$M_VL"   loopbridge    4 3 /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_3_kv_policy_iex
run_bfcl_arm "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail inc_exact 1 vl_lb_3_1_policy_iex

# Exact Re-Prefill (Policy R) controls at n<=2
run_bfcl_arm "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored reprefill 0 vl_lb_4_2_kv_policy_r
run_bfcl_arm "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail reprefill 0 vl_lb_3_1_policy_r

echo "[$(date +%H:%M:%S)] === ALL 11 ARMS BFCL v4 FULL 4-SPLIT (8,800 EPISODES) COMPLETE! ==="
