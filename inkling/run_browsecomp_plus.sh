#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true
export PYTHONPATH=/dev/shm/inkling/code
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /dev/shm/inkling/eval_browsecomp_plus /dev/shm/inkling/vllm_logs /dev/shm/inkling/logs

M_VL="/dev/shm/inkling/model_varloop"
M_MINI="/dev/shm/inkling/model"
M_JUDGE="/dev/shm/inkling/qwen3_32b_fp8"
URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"
BC_PY="/dev/shm/inkling/bc_venv/bin/python"
VLLM_PY="/dev/shm/vllm-venv/bin/python"
VLLM_BIN="/dev/shm/vllm-venv/bin/vllm"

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
  for g in 0 1 2 3 4 5 6 7; do
    for _ in $(seq 1 240); do
      if curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; then
        echo "[$(date +%H:%M:%S)] bc_${label} GPU $g READY"; break
      fi
      sleep 2
    done
    curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null
  done
}

run_bc_arm() {
  local lim="$1" model="$2" mode="$3" m="$4" n="$5" ckpt="$6" pairing="$7" policy="$8" apc="$9" label="${10}"
  local out_dir="/dev/shm/inkling/eval_browsecomp_plus/${label}"
  if [ -f "${out_dir}/browsecomp_plus.jsonl" ]; then
    local done_n
    done_n=$(wc -l < "${out_dir}/browsecomp_plus.jsonl" || echo 0)
    if [ "$done_n" -ge "$lim" ]; then
      echo "[$(date +%H:%M:%S)] SKIP BROWSECOMP-PLUS v2 (N=${lim}): ${label} (${done_n}/${lim} done)"
      return 0
    fi
  fi
  echo "[$(date +%H:%M:%S)] === BROWSECOMP-PLUS v2 (N=${lim}, max_steps=100, effort=high, T=1.0, top_p=1.0): ${label} (${mode} ${m}/${n} pairing=${pairing} policy=${policy} apc=${apc}) ==="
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
      > "/dev/shm/inkling/vllm_logs/bc2_n${lim}_${label}_gpu${g}.log" 2>&1 &
  done
  wait_ports "n${lim}_${label}"
  "$BC_PY" -u -m inkling.eval_browsecomp_plus \
    --bc-root /dev/shm/inkling/browsecomp_plus \
    --urls $URLS --model "$model" --output "$out_dir" \
    --reasoning-effort high --max-steps 100 --max-tokens-per-step 16384 --max-context-tokens 245760 \
    --temperature 1.0 --top-p 1.0 --seed 42 --concurrency 32 --limit "$lim"
  wait_gpus_empty
}

run_core_suite_at_limit() {
  local lim="$1"
  # 1. Official Native Baselines
  run_bc_arm "$lim" "$M_VL"   training_free 4 4 "" "" reprefill 1 vl_orig_4_4_apc
  run_bc_arm "$lim" "$M_VL"   training_free 3 3 "" "" reprefill 1 vl_orig_3_3_apc
  run_bc_arm "$lim" "$M_VL"   training_free 2 2 "" "" reprefill 1 vl_orig_2_2_apc
  run_bc_arm "$lim" "$M_VL"   training_free 1 1 "" "" reprefill 1 vl_orig_1_1_apc
  run_bc_arm "$lim" "$M_MINI" training_free 3 3 "" "" reprefill 1 mini_orig_3_3_apc

  # 2. Flagship LoopBridge with Policy I-exact (Global-3 Dual-View Shadow + Clean APC)
  run_bc_arm "$lim" "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_2_kv_policy_iex
  run_bc_arm "$lim" "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored inc_exact 1 vl_univ_3_2_policy_iex
  run_bc_arm "$lim" "$M_VL"   loopbridge    4 3 /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_3_kv_policy_iex
  run_bc_arm "$lim" "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail inc_exact 1 vl_lb_3_1_policy_iex
  run_bc_arm "$lim" "$M_MINI" loopbridge    3 2 /dev/shm/inkling/runs/lb_3_2_24m/checkpoint-24m.pt tail inc_exact 1 mini_lb_3_2_policy_iex
}

grade_all_arms() {
  wait_gpus_empty
  echo "[$(date +%H:%M:%S)] === BLIND OFFICIAL GRADER_TEMPLATE SCORING (External Qwen3-32B-FP8, T=0.0) ==="
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_BIN" serve "$M_JUDGE" \
      --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 32768 --gpu-memory-utilization 0.90 \
      > "/dev/shm/inkling/vllm_logs/bc2_judge_qwen3_gpu${g}.log" 2>&1 &
  done
  wait_ports "judge_qwen3"
  "$BC_PY" -u -m inkling.eval_browsecomp_plus \
    --urls $URLS --model "$M_JUDGE" --judge-api chat --concurrency 64 \
    --grade-dirs /dev/shm/inkling/eval_browsecomp_plus/*
  wait_gpus_empty
}

# PASS 1: Lean Core + Policy I-exact at N=200 + External Qwen3-32B-FP8 blind grading (finishes ~45 min!)
run_core_suite_at_limit 200
grade_all_arms

# PASS 2: Auto-resume and expand ALL 10 Core + Policy I-exact arms to 100% FULL N=830 + External Qwen3-32B-FP8 blind grading!
run_core_suite_at_limit 830
grade_all_arms

echo "[$(date +%H:%M:%S)] === ALL STREAMLINED BROWSECOMP-PLUS v2 + POLICY I-EXACT (N=830 FULL) COMPLETE! ==="
