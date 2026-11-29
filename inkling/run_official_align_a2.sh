#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true
export PYTHONPATH=/dev/shm/inkling/code
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /dev/shm/inkling/eval_official_align_topp1 /dev/shm/inkling/vllm_logs /dev/shm/inkling/logs

M_VL="/dev/shm/inkling/model_varloop"
M_MINI="/dev/shm/inkling/model"
DATA="/dev/shm/inkling/data/eval_official_exact"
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
  for g in 0 1 2 3 4 5 6 7; do
    for _ in $(seq 1 240); do
      if curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; then
        echo "[$(date +%H:%M:%S)] align_${label} GPU $g READY"; break
      fi
      sleep 2
    done
    curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null
  done
}

run_align_arm() {
  local model="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6" label="$7"
  local out_dir="/dev/shm/inkling/eval_official_align_topp1/${label}"
  # Skip if all 3 benches already complete at avg@4 (gpqa=792, gw=400, mrcr=400)
  if [ -f "${out_dir}/gpqa_diamond_high.jsonl" ] && [ -f "${out_dir}/graphwalks_bfs_256k.jsonl" ] && [ -f "${out_dir}/mrcr_8n_256k_512k.jsonl" ]; then
    local c1 c2 c3
    c1=$(wc -l < "${out_dir}/gpqa_diamond_high.jsonl")
    c2=$(wc -l < "${out_dir}/graphwalks_bfs_256k.jsonl")
    c3=$(wc -l < "${out_dir}/mrcr_8n_256k_512k.jsonl")
    if [ "$c1" -ge 792 ] && [ "$c2" -ge 400 ] && [ "$c3" -ge 400 ]; then
      echo "[$(date +%H:%M:%S)] SKIP OFFICIAL ALIGN (avg@4 complete): ${label}"
      return 0
    fi
  fi
  echo "[$(date +%H:%M:%S)] === OFFICIAL ALIGN (top_p=1.0, T=1.0, avg@4, GW=196K, GPQA/MRCR=131K): ${label} ==="
  wait_gpus_empty
  local extra=()
  [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
  [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_PY" -m inkling.vllm_loopbridge serve \
      --model "$model" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
      --port $((8000+g)) --max-model-len 655360 --gpu-memory-utilization 0.92 \
      > "/dev/shm/inkling/vllm_logs/align_${label}_gpu${g}.log" 2>&1 &
  done
  wait_ports "$label"
  "$VLLM_PY" -u -m inkling.eval_vllm \
    --urls $URLS --model "$model" --data "$DATA" --output "$out_dir" \
    --benches graphwalks_bfs_256k gpqa_diamond_high mrcr_8n_256k_512k \
    --temperature 1.0 --top-p 1.0 --n-samples 4 --seed 42 --concurrency 32 \
    --max-new-tokens-map "graphwalks_bfs_256k=196608,gpqa_diamond_high=131072,mrcr_8n_256k_512k=131072"
  wait_gpus_empty
}

# 1. Official Native Baselines (100% Thinking Machines generation_config.json parity: T=1.0, top_p=1.0, uncapped!)
run_align_arm "$M_MINI" training_free 3 3 "" "" mini_orig_3_3
run_align_arm "$M_VL"   training_free 4 4 "" "" vl_orig_4_4
run_align_arm "$M_VL"   training_free 3 3 "" "" vl_orig_3_3
run_align_arm "$M_VL"   training_free 2 2 "" "" vl_orig_2_2
run_align_arm "$M_VL"   training_free 1 1 "" "" vl_orig_1_1
run_align_arm "$M_VL"   training_free 5 5 "" "" vl_orig_5_5

# 2. Flagship LoopBridge (r=0 KV-Only & Core Asymmetric Models on exact same uncapped top_p=1.0 protocol!)
run_align_arm "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored vl_lb_4_2_kvonly
run_align_arm "$M_VL"   loopbridge    4 3 /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt anchored vl_lb_4_3_kvonly
run_align_arm "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored vl_univ_3_2
run_align_arm "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail vl_lb_3_1
run_align_arm "$M_MINI" loopbridge    3 2 /dev/shm/inkling/runs/lb_3_2_24m/checkpoint-24m.pt tail mini_lb_3_2

echo "[$(date +%H:%M:%S)] === ALL 11 OFFICIAL SINGLE-TURN ALIGNMENT ARMS (avg@4, top_p=1.0, uncapped) COMPLETE! ==="
