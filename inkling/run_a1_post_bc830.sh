#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true
export PYTHONPATH=/dev/shm/inkling/code
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /dev/shm/inkling/eval_swebench_high200_v2 /dev/shm/inkling/eval_tau2_bench_avg4 /dev/shm/inkling/vllm_logs /dev/shm/inkling/logs

M_VL="/dev/shm/inkling/model_varloop"
M_MINI="/dev/shm/inkling/model"
URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"
VLLM_PY="/dev/shm/vllm-venv/bin/python"

wait_gpus_empty() {
  for p in $(pgrep -f "vllm serve|vllm_loopbridge" 2>/dev/null || true); do
    kill -9 "$p" 2>/dev/null || true
  done
  sleep 2
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " "); do
    kill -9 "$p" 2>/dev/null || true
  done
  for _ in $(seq 1 40); do
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'BEGIN{m=0} $1>m{m=$1} END{print m}')
    if [ "${used:-0}" -lt 500 ]; then return 0; fi
    sleep 2
  done
}

wait_ports() {
  local label="$1"
  local ngpu="${2:-8}"
  for g in $(seq 0 $((ngpu - 1))); do
    for _ in $(seq 1 300); do
      if curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; then
        echo "[$(date +%H:%M:%S)] ${label} GPU $g READY"; break
      fi
      sleep 2
    done
    curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null
  done
}

run_swe_high200_arm() {
  local lim="$1" model="$2" mode="$3" m="$4" n="$5" ckpt="$6" pairing="$7" policy="$8" apc="$9" label="${10}"
  local out_dir="/dev/shm/inkling/eval_swebench_high200_v2/${label}"
  if [ -f "${out_dir}/swebench_verified.jsonl" ] && [ "$(wc -l < "${out_dir}/swebench_verified.jsonl")" -ge "$lim" ]; then
    echo "[$(date +%H:%M:%S)] SKIP SWE high200 v2 (N=${lim}): ${label}"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] === SWE-BENCH HIGH200 v2 (N=${lim}, APC-ON, top_p=1.0, git-diff-HEAD): ${label} ==="
  wait_gpus_empty
  local extra=()
  [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
  [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
  [ -n "$policy" ] && extra+=(--multi-turn-policy "$policy")
  [ "$apc" = "1" ] && extra+=(--enable-prefix-caching)
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_PY" -m inkling.vllm_loopbridge serve \
      --model "$model" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
      --port $((8000+g)) --max-model-len 262144 --gpu-memory-utilization 0.92 \
      > "/dev/shm/inkling/vllm_logs/swe2_n${lim}_${label}_gpu${g}.log" 2>&1 &
  done
  wait_ports "swe2_n${lim}_${label}" 8
  "$VLLM_PY" -u -m inkling.eval_swebench_verified \
    --urls $URLS --model "$model" --output "$out_dir" \
    --reasoning-effort high --max-steps 200 --max-tokens-per-step 16384 --max-context-tokens 245760 \
    --n-samples 1 --concurrency 24 --limit "$lim" \
    --temperature 1.0 --top-p 1.0 --seed 42
  {
    for g in 0 1 2 3 4 5 6 7; do
      echo "=== GPU $g ==="
      curl -sf "http://127.0.0.1:$((8000+g))/metrics" | grep -E "prefix_cache_(hits|queries)_total" || true
    done
  } > "${out_dir}/vllm_apc_metrics_n${lim}.txt"
  wait_gpus_empty
}

run_swe_suite() {
  local lim="$1"
  # Official Native Baselines (ALL with APC ON + top_p=1.0 + patched git diff HEAD!)
  run_swe_high200_arm "$lim" "$M_VL"   training_free 4 4 "" "" reprefill 1 vl_orig_4_4_apc
  run_swe_high200_arm "$lim" "$M_VL"   training_free 3 3 "" "" reprefill 1 vl_orig_3_3_apc
  run_swe_high200_arm "$lim" "$M_VL"   training_free 2 2 "" "" reprefill 1 vl_orig_2_2_apc
  run_swe_high200_arm "$lim" "$M_VL"   training_free 1 1 "" "" reprefill 1 vl_orig_1_1_apc
  run_swe_high200_arm "$lim" "$M_MINI" training_free 3 3 "" "" reprefill 1 mini_orig_3_3_apc

  # Flagship LoopBridge Pareto Frontier (Policy I-exact)
  run_swe_high200_arm "$lim" "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_2_kv_policy_iex
  run_swe_high200_arm "$lim" "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored inc_exact 1 vl_univ_3_2_policy_iex
  run_swe_high200_arm "$lim" "$M_VL"   loopbridge    4 3 /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_3_kv_policy_iex
  run_swe_high200_arm "$lim" "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail inc_exact 1 vl_lb_3_1_policy_iex
}

# PASS 1: Audit-clean SWE-bench Verified high200 (N=50 stratified, all APC ON!)
run_swe_suite 50

# PASS 2: Expand all 9 core arms to full 155 zero-Docker gold-verified tasks!
run_swe_suite 155

echo "[$(date +%H:%M:%S)] === ALL SWE-BENCH HIGH200 v2 (APC-ON, N=50 & N=155) COMPLETE! ==="
