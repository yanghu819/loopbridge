#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true
export PYTHONPATH=/dev/shm/inkling/code
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p /dev/shm/inkling/multiturn_systems_iex_b300 \
         /dev/shm/inkling/eval_tau2_bench_avg4 \
         /dev/shm/inkling/eval_browsecomp_plus_s101 \
         /dev/shm/inkling/eval_browsecomp_plus_s102 \
         /dev/shm/inkling/vllm_logs \
         /dev/shm/inkling/logs

# Zero-idle handoff from run_a1_bfcl_v2.sh
if [ -n "${WAIT_PID:-}" ]; then
  echo "[$(date +%H:%M:%S)] Waiting for PID ${WAIT_PID} (BFCL v4 full 4-split) to exit..."
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 3
  done
  echo "[$(date +%H:%M:%S)] PID ${WAIT_PID} exited — launching Stage 1 (Live Policy I-exact Systems Grid) -> Stage 2 (tau2 avg@4 13/13) -> Stage 3-4 (BrowseComp-Plus avg@2/avg@3)!"
fi

M_VL="/dev/shm/inkling/model_varloop"
M_MINI="/dev/shm/inkling/model"
M_JUDGE="/dev/shm/inkling/qwen3_32b_fp8"
URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"
AGENT_URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006"
USER_URL="http://127.0.0.1:8007"
VLLM_PY="/dev/shm/vllm-venv/bin/python"
VLLM_BIN="/dev/shm/vllm-venv/bin/vllm"
TAU2_PY="/dev/shm/inkling/tau2_venv/bin/python"
BC_PY="/dev/shm/inkling/bc_venv/bin/python"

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

wait_port() {
  local port="$1" label="$2"
  for _ in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[$(date +%H:%M:%S)] ${label} port ${port} READY"
      return 0
    fi
    sleep 2
  done
  curl -sf "http://127.0.0.1:${port}/health" >/dev/null
}

wait_all_ports() {
  local label="$1"
  for g in 0 1 2 3 4 5 6 7; do
    wait_port $((8000+g)) "${label}_gpu${g}"
  done
}

# ============================================================================
# STAGE 1: Isolated 1x B300 Live Policy I-exact vs Official APC Systems Grid
# (8 isolated GPUs in parallel, 0 cross-GPU contention, repeats=3 + APC metrics)
# ============================================================================
run_stage1_systems_grid() {
  local out_root="/dev/shm/inkling/multiturn_systems_iex_b300"
  local labels=(vl_orig_4_4_apc vl_orig_3_3_apc vl_orig_2_2_apc vl_orig_1_1_apc vl_lb_4_3_policy_iex vl_lb_4_2_policy_iex vl_univ_3_2_policy_iex vl_lb_3_1_policy_iex)
  local need=0
  for lb in "${labels[@]}"; do
    [ ! -f "${out_root}/${lb}.json" ] && need=1
  done
  if [ "$need" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] SKIP STAGE 1: All 8 live Policy I-exact systems JSONs already exist."
    return 0
  fi

  echo "[$(date +%H:%M:%S)] === STAGE 1: Live Policy I-exact vs Official APC Systems Grid (8 isolated 1x B300 GPUs in parallel, repeats=3) ==="
  wait_gpus_empty

  # Launch 8 independent 1x-B300 servers on GPUs 0..7
  CUDA_VISIBLE_DEVICES=0 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode training_free --m 4 --n 4 --enable-prefix-caching --port 8000 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu0.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode training_free --m 3 --n 3 --enable-prefix-caching --port 8001 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu1.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode training_free --m 2 --n 2 --enable-prefix-caching --port 8002 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu2.log 2>&1 &
  CUDA_VISIBLE_DEVICES=3 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode training_free --m 1 --n 1 --enable-prefix-caching --port 8003 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu3.log 2>&1 &
  CUDA_VISIBLE_DEVICES=4 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode loopbridge --m 4 --n 3 --checkpoint /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt --pass-pairing anchored --multi-turn-policy inc_exact --enable-prefix-caching --port 8004 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu4.log 2>&1 &
  CUDA_VISIBLE_DEVICES=5 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode loopbridge --m 4 --n 2 --checkpoint /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt --pass-pairing anchored --multi-turn-policy inc_exact --enable-prefix-caching --port 8005 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu5.log 2>&1 &
  CUDA_VISIBLE_DEVICES=6 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode loopbridge --m 3 --n 2 --checkpoint /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt --pass-pairing anchored --multi-turn-policy inc_exact --enable-prefix-caching --port 8006 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu6.log 2>&1 &
  CUDA_VISIBLE_DEVICES=7 "$VLLM_PY" -m inkling.vllm_loopbridge serve --model "$M_VL" --mode loopbridge --m 3 --n 1 --checkpoint /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt --pass-pairing tail --multi-turn-policy inc_exact --enable-prefix-caching --port 8007 --max-model-len 131072 --gpu-memory-utilization 0.92 > /dev/shm/inkling/vllm_logs/sysiex_gpu7.log 2>&1 &

  wait_all_ports "sysiex"

  local cpids=()
  for g in 0 1 2 3 4 5 6 7; do
    local lb="${labels[$g]}"
    "$VLLM_PY" -u -m inkling.bench_multiturn_systems \
      --url "http://127.0.0.1:$((8000+g))" --model "$M_VL" \
      --label "$lb" --repeats 3 \
      --output "${out_root}/${lb}.json" &
    cpids+=($!)
  done
  for p in "${cpids[@]}"; do
    wait "$p"
  done

  {
    for g in 0 1 2 3 4 5 6 7; do
      echo "=== GPU $g (${labels[$g]}) ==="
      curl -sf "http://127.0.0.1:$((8000+g))/metrics" | grep -E "prefix_cache_(hits|queries)_total" || true
    done
  } > "${out_root}/vllm_apc_metrics.txt"

  wait_gpus_empty
  echo "[$(date +%H:%M:%S)] === STAGE 1 COMPLETE! ==="
}

# ============================================================================
# STAGE 2: Complete tau2-bench avg@4 to 13/13 balanced k=4 (14,456 episodes)
#   - vl_univ_3_2_policy_r seed 300 (fills only missing seed)
#   - mini_lb_3_2_policy_iex seeds 300,301,302,303 (completes Mini 3/2 vs 3/3)
# ============================================================================
run_tau2_extra() {
  local model="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6" policy="$7" apc="$8" label="$9" seeds_csv="${10}"
  IFS=',' read -r -a seeds <<< "$seeds_csv"
  local need=0
  for s in "${seeds[@]}"; do
    local d="/dev/shm/inkling/eval_tau2_bench_avg4/${label}_s${s}"
    if [ ! -f "${d}/tau2_bench.jsonl" ] || [ "$(wc -l < "${d}/tau2_bench.jsonl" || echo 0)" -lt 278 ]; then
      need=1
    fi
  done
  if [ "$need" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] SKIP STAGE 2 tau2: ${label} (${seeds_csv}) complete."
    return 0
  fi

  echo "[$(date +%H:%M:%S)] === STAGE 2 tau2-bench: ${label} seeds=${seeds_csv} ==="
  wait_gpus_empty
  # GPU 7 fixed user simulator (Inkling-2-Mini Orig 3/3, APC ON)
  CUDA_VISIBLE_DEVICES=7 "$VLLM_PY" -m inkling.vllm_loopbridge serve \
    --model "$M_MINI" --mode training_free --m 3 --n 3 --enable-prefix-caching \
    --port 8007 --max-model-len 131072 --gpu-memory-utilization 0.92 \
    > /dev/shm/inkling/vllm_logs/tau2s2_user_gpu7.log 2>&1 &
  local extra=()
  [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
  [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
  [ -n "$policy" ] && extra+=(--multi-turn-policy "$policy")
  [ "$apc" = "1" ] && extra+=(--enable-prefix-caching)
  for g in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_PY" -m inkling.vllm_loopbridge serve \
      --model "$model" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
      --port $((8000+g)) --max-model-len 131072 --gpu-memory-utilization 0.92 \
      > "/dev/shm/inkling/vllm_logs/tau2s2_${label}_gpu${g}.log" 2>&1 &
  done
  wait_all_ports "tau2s2_${label}"

  for s in "${seeds[@]}"; do
    local d="/dev/shm/inkling/eval_tau2_bench_avg4/${label}_s${s}"
    if [ -f "${d}/tau2_bench.jsonl" ] && [ "$(wc -l < "${d}/tau2_bench.jsonl" || echo 0)" -ge 278 ]; then
      continue
    fi
    echo "[$(date +%H:%M:%S)] --- tau2 ${label} seed=${s} (278 FULL) ---"
    "$TAU2_PY" -u -m inkling.eval_tau2_bench \
      --agent-urls $AGENT_URLS --agent-model "$model" \
      --user-url "$USER_URL" --user-model "$M_MINI" \
      --output "$d" \
      --domains airline retail telecom --split base \
      --reasoning-effort high --user-effort low \
      --max-steps 200 --max-tokens-per-step 8192 --max-context-tokens 131072 \
      --temperature 1.0 --top-p 1.0 --seed "$s" --concurrency 21
    {
      for g in 0 1 2 3 4 5 6; do
        echo "=== GPU $g ==="
        curl -sf "http://127.0.0.1:$((8000+g))/metrics" | grep -E "prefix_cache_(hits|queries)_total" || true
      done
    } > "${d}/vllm_apc_metrics.txt"
  done
  wait_gpus_empty
}

# ============================================================================
# STAGES 3 & 4: BrowseComp-Plus FULL N=830 Seed 2 (s101 -> avg@2) & Seed 3 (s102 -> avg@3)
# All 10 Pure-Pareto Main Arms + Blind External Qwen3-32B-FP8 Judge (T=0.0)
# ============================================================================
run_bc_seed_arm() {
  local seed="$1" root="$2" model="$3" mode="$4" m="$5" n="$6" ckpt="$7" pairing="$8" policy="$9" apc="${10}" label="${11}"
  local out_dir="${root}/${label}"
  if [ -f "${out_dir}/browsecomp_plus.jsonl" ] && [ "$(wc -l < "${out_dir}/browsecomp_plus.jsonl" || echo 0)" -ge 830 ]; then
    echo "[$(date +%H:%M:%S)] SKIP BC-Plus s${seed} (830/830): ${label}"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] === BROWSECOMP-PLUS FULL N=830 (seed=${seed}, effort=high, T=1.0, top_p=1.0, APC=${apc}): ${label} ==="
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
      > "/dev/shm/inkling/vllm_logs/bc_s${seed}_${label}_gpu${g}.log" 2>&1 &
  done
  wait_all_ports "bc_s${seed}_${label}"
  "$BC_PY" -u -m inkling.eval_browsecomp_plus \
    --bc-root /dev/shm/inkling/browsecomp_plus \
    --urls $URLS --model "$model" --output "$out_dir" \
    --reasoning-effort high --max-steps 100 --max-tokens-per-step 16384 --max-context-tokens 245760 \
    --temperature 1.0 --top-p 1.0 --seed "$seed" --concurrency 32 --limit 830
  {
    for g in 0 1 2 3 4 5 6 7; do
      echo "=== GPU $g ==="
      curl -sf "http://127.0.0.1:$((8000+g))/metrics" | grep -E "prefix_cache_(hits|queries)_total" || true
    done
  } > "${out_dir}/vllm_apc_metrics.txt"
  wait_gpus_empty
}

grade_bc_root() {
  local root="$1" tag="$2"
  wait_gpus_empty
  echo "[$(date +%H:%M:%S)] === BLIND OFFICIAL GRADER_TEMPLATE SCORING (${tag}, External Qwen3-32B-FP8, T=0.0) ==="
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g "$VLLM_BIN" serve "$M_JUDGE" \
      --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 32768 --gpu-memory-utilization 0.90 \
      > "/dev/shm/inkling/vllm_logs/bc_judge_${tag}_gpu${g}.log" 2>&1 &
  done
  wait_all_ports "judge_${tag}"
  "$BC_PY" -u -m inkling.eval_browsecomp_plus \
    --urls $URLS --model "$M_JUDGE" --judge-api chat --concurrency 64 \
    --grade-dirs ${root}/*
  wait_gpus_empty
}

run_bc_full_seed() {
  local seed="$1" root="$2"
  # Flagship VarLoop Pure-Pareto pairs first, then Mini pair
  run_bc_seed_arm "$seed" "$root" "$M_VL"   loopbridge    4 2 /dev/shm/inkling/runs/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_2_kv_policy_iex
  run_bc_seed_arm "$seed" "$root" "$M_VL"   training_free 2 2 "" "" reprefill 1 vl_orig_2_2_apc
  run_bc_seed_arm "$seed" "$root" "$M_VL"   loopbridge    4 3 /dev/shm/inkling/runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt anchored inc_exact 1 vl_lb_4_3_kv_policy_iex
  run_bc_seed_arm "$seed" "$root" "$M_VL"   training_free 3 3 "" "" reprefill 1 vl_orig_3_3_apc
  run_bc_seed_arm "$seed" "$root" "$M_VL"   training_free 4 4 "" "" reprefill 1 vl_orig_4_4_apc
  run_bc_seed_arm "$seed" "$root" "$M_VL"   loopbridge    3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored inc_exact 1 vl_univ_3_2_policy_iex
  run_bc_seed_arm "$seed" "$root" "$M_VL"   loopbridge    3 1 /dev/shm/inkling/runs/vl_lb_3_1_24m/checkpoint-24m.pt tail inc_exact 1 vl_lb_3_1_policy_iex
  run_bc_seed_arm "$seed" "$root" "$M_VL"   training_free 1 1 "" "" reprefill 1 vl_orig_1_1_apc
  run_bc_seed_arm "$seed" "$root" "$M_MINI" training_free 3 3 "" "" reprefill 1 mini_orig_3_3_apc
  run_bc_seed_arm "$seed" "$root" "$M_MINI" loopbridge    3 2 /dev/shm/inkling/runs/lb_3_2_24m/checkpoint-24m.pt tail inc_exact 1 mini_lb_3_2_policy_iex
  grade_bc_root "$root" "s${seed}"
}

# === EXECUTE ALL 4 STAGES ===
run_stage1_systems_grid
run_tau2_extra "$M_VL"   loopbridge 3 2 /dev/shm/inkling/runs/vl_lb_universal_kvonly_nosynth_18m/checkpoint-18m.pt anchored reprefill 0 vl_univ_3_2_policy_r "300"
run_tau2_extra "$M_MINI" loopbridge 3 2 /dev/shm/inkling/runs/lb_3_2_24m/checkpoint-24m.pt tail inc_exact 1 mini_lb_3_2_policy_iex "300,301,302,303"
run_bc_full_seed 101 /dev/shm/inkling/eval_browsecomp_plus_s101
run_bc_full_seed 102 /dev/shm/inkling/eval_browsecomp_plus_s102

echo "[$(date +%H:%M:%S)] === ALL POST-BFCL STAGES (LIVE POLICY I-EXACT SYSTEMS + TAU2 13/13 AVG@4 + BROWSECOMP-PLUS AVG@3) COMPLETE! ==="
