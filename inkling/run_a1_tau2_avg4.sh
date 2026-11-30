#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true
export PYTHONPATH=/dev/shm/inkling/code
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /dev/shm/inkling/eval_tau2_bench_avg4 /dev/shm/inkling/vllm_logs /dev/shm/inkling/logs

# Wait cleanly for any active run_a1_post_bc830.sh to finish (zero idle gap, zero overlap)
if [ -n "${WAIT_PID:-}" ]; then
  echo "[$(date +%H:%M:%S)] Waiting for PID ${WAIT_PID} to finish..."
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 3
  done
  echo "[$(date +%H:%M:%S)] PID ${WAIT_PID} finished — launching tau2-bench v2 avg@4 (seeds 301-303) immediately!"
fi

M_VL="/dev/shm/inkling/model_varloop"
M_MINI="/dev/shm/inkling/model"
AGENT_URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006"
USER_URL="http://127.0.0.1:8007"
TAU2_PY="/dev/shm/inkling/tau2_venv/bin/python"
VLLM_PY="/dev/shm/vllm-venv/bin/python"
AGENT_PIDS=()

kill_agents() {
  for p in "${AGENT_PIDS[@]:-}"; do
    kill -9 "$p" 2>/dev/null || true
  done
  AGENT_PIDS=()
  for g in 0 1 2 3 4 5 6; do
    for p in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " "); do
      kill -9 "$p" 2>/dev/null || true
    done
  done
  for _ in $(seq 1 40); do
    local maxu=0
    for g in 0 1 2 3 4 5 6; do
      local u
      u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")
      [ "${u:-0}" -gt "$maxu" ] && maxu="$u"
    done
    if [ "$maxu" -lt 500 ]; then return 0; fi
    sleep 2
  done
}

wait_port() {
  local port="$1" label="$2"
  for _ in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[$(date +%H:%M:%S)] tau2avg4_${label} port ${port} READY"
      return 0
    fi
    sleep 2
  done
  curl -sf "http://127.0.0.1:${port}/health" >/dev/null
}

ensure_user_sim() {
  if curl -sf "${USER_URL}/health" >/dev/null 2>&1; then
    return 0
  fi
  echo "[$(date +%H:%M:%S)] === Starting FIXED User Simulator + NL Judge on GPU 7 (Inkling-2-Mini Orig 3/3, APC ON) ==="
  for p in $(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " "); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 2
  CUDA_VISIBLE_DEVICES=7 "$VLLM_PY" -m inkling.vllm_loopbridge serve \
    --model "$M_MINI" --mode training_free --m 3 --n 3 --enable-prefix-caching \
    --port 8007 --max-model-len 131072 --gpu-memory-utilization 0.92 \
    > /dev/shm/inkling/vllm_logs/tau2avg4_fixed_user_sim_gpu7.log 2>&1 &
  wait_port 8007 "fixed_user_sim"
}

run_tau2_arm_seeds() {
  local model="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6" policy="$7" apc="$8" label="$9"
  local need_any=0
  for seed in 301 302 303; do
    local out_dir="/dev/shm/inkling/eval_tau2_bench_avg4/${label}_s${seed}"
    if [ ! -f "${out_dir}/tau2_bench.jsonl" ] || [ "$(wc -l < "${out_dir}/tau2_bench.jsonl" || echo 0)" -lt 278 ]; then
      need_any=1
    fi
  done
  if [ "$need_any" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] SKIP TAU2 AVG4 (all 3 seeds 278/278): ${label}"
    return 0
  fi

  ensure_user_sim
  echo "[$(date +%H:%M:%S)] === TAU2-BENCH v2 AVG@4 (seeds 301-303 x 278 FULL): ${label} ==="
  kill_agents
  local extra=()
  [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
  [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
  [ -n "$policy" ] && extra+=(--multi-turn-policy "$policy")
  [ "$apc" = "1" ] && extra+=(--enable-prefix-caching)
  for g in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_PY" -m inkling.vllm_loopbridge serve \
      --model "$model" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
      --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.92 \
      > "/dev/shm/inkling/vllm_logs/tau2avg4_${label}_gpu${g}.log" 2>&1 &
    AGENT_PIDS+=($!)
  done
  for g in 0 1 2 3 4 5 6; do
    wait_port $((8000+g)) "${label}_gpu${g}"
  done

  for seed in 301 302 303; do
    local out_dir="/dev/shm/inkling/eval_tau2_bench_avg4/${label}_s${seed}"
    if [ -f "${out_dir}/tau2_bench.jsonl" ] && [ "$(wc -l < "${out_dir}/tau2_bench.jsonl" || echo 0)" -ge 278 ]; then
      echo "[$(date +%H:%M:%S)] SKIP ${label} seed=${seed} (already 278/278)"
      continue
    fi
    echo "[$(date +%H:%M:%S)] --- Running ${label} seed=${seed} (278 FULL) ---"
    "$TAU2_PY" -u -m inkling.eval_tau2_bench \
      --agent-urls $AGENT_URLS --agent-model "$model" \
      --user-url "$USER_URL" --user-model "$M_MINI" \
      --output "$out_dir" \
      --domains airline retail telecom --split base \
      --reasoning-effort high --user-effort low \
      --max-steps 200 --max-tokens-per-step 8192 --max-context-tokens 131072 \
      --temperature 1.0 --top-p 1.0 --seed "$seed" --concurrency 21
    {
      for g in 0 1 2 3 4 5 6; do
        echo "=== GPU $g ==="
        curl -sf "http://127.0.0.1:$((8000+g))/metrics" | grep -E "prefix_cache_(hits|queries)_total" || true
      done
    } > "${out_dir}/vllm_apc_metrics.txt"
  done
  kill_agents
}

kill_agents
ensure_user_sim

# 1. Core Pareto Frontier: Policy I-exact + Official Native Baselines (all 3 extra seeds -> avg@4 with seed 300!)
run_tau2_arm_seeds "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_2_kv_policy_iex
run_tau2_arm_seeds "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored inc_exact 1 vl_univ_3_2_policy_iex
run_tau2_arm_seeds "$M_VL"   loopbridge    4 3 /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_3_kv_policy_iex
run_tau2_arm_seeds "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail inc_exact 1 vl_lb_3_1_policy_iex

run_tau2_arm_seeds "$M_VL"   training_free 4 4 "" "" reprefill 1 vl_orig_4_4_apc
run_tau2_arm_seeds "$M_VL"   training_free 3 3 "" "" reprefill 1 vl_orig_3_3_apc
run_tau2_arm_seeds "$M_VL"   training_free 2 2 "" "" reprefill 1 vl_orig_2_2_apc
run_tau2_arm_seeds "$M_VL"   training_free 1 1 "" "" reprefill 1 vl_orig_1_1_apc
run_tau2_arm_seeds "$M_MINI" training_free 3 3 "" "" reprefill 1 mini_orig_3_3_apc

# 2. Exact Re-Prefill (Policy R) flagship arms for full avg@4 comparison
run_tau2_arm_seeds "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored reprefill 0 vl_lb_4_2_kv_policy_r
run_tau2_arm_seeds "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail reprefill 0 vl_lb_3_1_policy_r
run_tau2_arm_seeds "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored reprefill 0 vl_univ_3_2_policy_r

echo "[$(date +%H:%M:%S)] === ALL 12 ARMS x 3 EXTRA SEEDS TAU2-BENCH v2 AVG@4 COMPLETE! ==="
