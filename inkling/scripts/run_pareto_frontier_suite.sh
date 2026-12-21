#!/usr/bin/env bash
# Pareto Frontier Experimental Suite (~55 min total on an 8-GPU node):
#   1. [~3 min,  1 GPU] Isolated single-GPU sequential timing for LB 3/1, LB 4/1, Orig 1/1, Orig 4/4 (incl. 240K B=1).
#   2. [~16 min, 5->3 GPUs] Hardware Serving Pareto (TPS/GPU vs TPS/User)
#      across 4K (B=1..64) & 64K (B=1..8) + <=80 GiB GPU VRAM Memory-Budget Verification (nvidia-smi verified).
#   3. [~35 min, 8 GPUs] Long-Context Effective Capacity Decay Curve (MRCR v2 8-needle:
#      16K -> 32K -> 64K -> 128K -> 256K, top_p=1.0 avg@2, anchored to existing 512K avg@4).
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
M_VL="${M_VL:-${MODEL_VL:?Set M_VL or MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}}"
CKPT_ROOT="${CKPT_ROOT:-${CKPT_DIR:-${REPO}/checkpoints/tml-d24-varloop}}"
[[ -d "${CKPT_ROOT}/tml-d24-varloop" ]] && CKPT_ROOT="${CKPT_ROOT}/tml-d24-varloop"
OUT="${OUT:-${REPO}/eval_pareto_suite}"
MRCR_DATA="${MRCR_DATA:-${REPO}/eval_mrcr_decay}"
RAW_DIR="${RAW_DIR:-${REPO}/data/official_sec5}"
PROMPT_SRC="${PROMPT_SRC:-${REPO}/eval_official_exact/mrcr_8n_256k_512k.jsonl}"

export PYTHONPATH="$REPO"
mkdir -p "$OUT/vllm_logs" "$OUT/hw_pareto" "$OUT/cap_80g" "$OUT/lb31_240k" "$OUT/mrcr_decay"

SERVER_PIDS=()
wait_gpus_empty() {
  for pid in "${SERVER_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  SERVER_PIDS=()
  sleep 2
}
trap wait_gpus_empty EXIT

wait_port_list() {
  local label="$1"; shift
  local idx=0
  for p in "$@"; do
    local pid="${SERVER_PIDS[$idx]:-}"
    local deadline=$((SECONDS + 480))
    until curl -sf "http://127.0.0.1:${p}/health" >/dev/null 2>&1; do
      if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
        echo "ERROR: ${label} vLLM server on port ${p} exited prematurely; inspect ${OUT}/vllm_logs/" >&2
        exit 1
      fi
      if (( SECONDS >= deadline )); then
        echo "ERROR: timed out waiting for ${label} http://127.0.0.1:${p}/health" >&2
        exit 1
      fi
      sleep 2
    done
    echo "[$(date +%H:%M:%S)] ${label} port ${p} READY"
    idx=$((idx + 1))
  done
}

# Helper to spawn one vLLM server on a specific GPU/port
launch_arm() {
  local gpu="$1" port="$2" util="$3" maxlen="$4" mode="$5" m="$6" n="$7" ckpt="$8" pairing="$9" policy="${10}" log="${11}" no_ext="${12:-0}"
  if [ "$mode" = "native" ]; then
    local extra=()
    [ "$policy" = "apc" ] && extra+=(--enable-prefix-caching) || extra+=(--no-enable-prefix-caching)
    [ "$no_ext" = "1" ] && extra+=(--no-enable-extensible-kv-cache)
    # Match LoopBridge's default --max-num-batched-tokens 16384 for fair TTFT/chunked-prefill parity
    # (note: archived eval_hardware_pareto.json ran native without this explicit flag; steady-state decode TPS is unaffected).
    CUDA_VISIBLE_DEVICES=$gpu "$VLLM_BIN" serve "$M_VL" \
      --tensor-parallel-size 1 --port "$port" --max-model-len "$maxlen" --gpu-memory-utilization "$util" \
      --max-num-batched-tokens 16384 "${extra[@]}" \
      --hf-overrides "{\"text_config\": {\"loop_config\": {\"num_passes\": 3, \"core_start\": 6, \"core_end\": 18, \"gate_rank\": 64, \"is_varloop\": true}, \"loop_num_passes\": ${m}}}" \
      > "$log" 2>&1 &
    SERVER_PIDS+=($!)
  else
    local extra=()
    [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
    [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
    if [ "$policy" = "inc_exact" ]; then
      extra+=(--multi-turn-policy inc_exact --enable-prefix-caching)
      [ "${NO_AUTO_CAP:-0}" = "1" ] && extra+=(--no-auto-cap-gpu-util)
    else
      extra+=(--multi-turn-policy reprefill)
    fi
    local tail_extra=()
    if [ "$no_ext" = "1" ] && [ "$policy" != "inc_exact" ]; then
      tail_extra+=(--extra-args --no-enable-extensible-kv-cache)
    fi
    CUDA_VISIBLE_DEVICES=$gpu "$VLLM_PY" -m inkling.vllm_loopbridge serve \
      --model "$M_VL" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
      --port "$port" --max-model-len "$maxlen" --gpu-memory-utilization "$util" \
      "${tail_extra[@]}" \
      > "$log" 2>&1 &
    SERVER_PIDS+=($!)
  fi
}

# =============================================================================
# STEP 1 (~6 min, 1 GPU strictly sequential!): Unconfounded single-GPU sequential timing
# Measures LB 3/1 240K B=1 (Table 25 / Fig. 17) AND eliminates cross-GPU host jitter between
# Orig 1/1, LB 4/1, LB 3/1 at 4K B=16, 16K B=8, 128K B=1, 240K B=1!
# =============================================================================
if [ ! -f "$OUT/lb31_240k/vl_lb_4_1_seq.json" ]; then
  echo "[$(date +%H:%M:%S)] === STEP 1: Strictly Sequential Single-GPU Timing (Orig 4/4, Orig 1/1, LB 3/1, LB 4/1) ==="
  REGIMES_S1="4096:16:512,16384:8:512,131072:1:512,245760:1:256"
  for spec in \
    "vl_orig_4_4_seq|native|4|4||" \
    "vl_orig_1_1_seq|native|1|1||" \
    "vl_lb_3_1_seq|loopbridge|3|1|${CKPT_ROOT}/loopbridge-3x1-24m/checkpoint-24m.pt|tail" \
    "vl_lb_4_1_seq|loopbridge|4|1|${CKPT_ROOT}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt|tail"; do
    IFS='|' read -r name mode m n ckpt pairing <<< "$spec"
    [ -f "$OUT/lb31_240k/${name}.json" ] && continue
    wait_gpus_empty
    launch_arm 0 8000 0.90 262144 "$mode" "$m" "$n" "$ckpt" "$pairing" noapc "$OUT/vllm_logs/s1_${name}.log"
    wait_port_list "s1_${name}" 8000
    "$VLLM_PY" -m inkling.bench_vllm_timing --label "$name" --url http://127.0.0.1:8000 --model "$M_VL" \
      --prompt-source "$PROMPT_SRC" --regimes "$REGIMES_S1" --repeats 3 --seed 42 \
      --output "$OUT/lb31_240k/${name}.json"
    wait_gpus_empty
  done
  echo "[$(date +%H:%M:%S)] === STEP 1 DONE ==="
fi

# =============================================================================
# STEP 2A (~10 min, 5 GPUs parallel): Hardware Serving Pareto (TPS/GPU vs TPS/User)
# Full concurrency sweep at 4K (B=1..64) AND KV-bound 64K (B=1..8), 0% APC!
# =============================================================================
if [ ! -f "$OUT/hw_pareto/vl_lb_4_2_kv.json" ]; then
  echo "[$(date +%H:%M:%S)] === STEP 2A: Hardware Pareto 4K (B=1..64) & 64K (B=1..8) (5 GPUs parallel) ==="
  wait_gpus_empty
  launch_arm 0 8000 0.90 131072 native     4 4 "" "" noapc "$OUT/vllm_logs/s2a_orig44.log"
  launch_arm 1 8001 0.90 131072 native     3 3 "" "" noapc "$OUT/vllm_logs/s2a_orig33.log"
  launch_arm 2 8002 0.90 131072 native     2 2 "" "" noapc "$OUT/vllm_logs/s2a_orig22.log"
  launch_arm 3 8003 0.90 131072 loopbridge 4 2 "${CKPT_ROOT}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt"       anchored noapc "$OUT/vllm_logs/s2a_lb42.log"
  launch_arm 4 8004 0.90 131072 loopbridge 4 1 "${CKPT_ROOT}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt"    tail     noapc "$OUT/vllm_logs/s2a_lb41.log"
  wait_port_list "step2a_hw" 8000 8001 8002 8003 8004

  REGIMES_HW="4096:1:256,4096:2:256,4096:4:256,4096:8:256,4096:16:256,4096:32:256,4096:64:256,65536:1:256,65536:2:256,65536:4:256,65536:8:256"
  PIDS=()
  for spec in "0:vl_orig_4_4" "1:vl_orig_3_3" "2:vl_orig_2_2" "3:vl_lb_4_2_kv" "4:vl_lb_4_1"; do
    g="${spec%%:*}"; name="${spec#*:}"
    "$VLLM_PY" -m inkling.bench_vllm_timing --label "$name" --url "http://127.0.0.1:$((8000+g))" --model "$M_VL" \
      --prompt-source "$PROMPT_SRC" --regimes "$REGIMES_HW" --repeats 2 --seed 42 \
      --output "$OUT/hw_pareto/${name}.json" > "$OUT/vllm_logs/s2a_client_${name}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
  wait_gpus_empty
  echo "[$(date +%H:%M:%S)] === STEP 2A DONE ==="
fi

# =============================================================================
# STEP 2B (~6 min, 3 GPUs parallel): <= 80 GiB GPU VRAM Memory-Budget Verification
# Proves 26.4B LB 4/2 (both single-turn & Policy I-exact) runs cleanly inside <= 80 GiB!
# =============================================================================
if [ ! -f "$OUT/cap_80g/lb_4_2_iex_80g.json" ]; then
  echo "[$(date +%H:%M:%S)] === STEP 2B: <= 80 GiB GPU VRAM Memory-Budget Verification (3 GPUs parallel) ==="
  wait_gpus_empty
  # Auto-compute gpu_memory_utilization targeting ~69 GiB (single-turn) / ~74 GiB (Policy I-exact, incl. 1.5x shadow)
  # for whatever GPU VRAM is attached (override via UTIL_80G_ST / UTIL_80G_IEX).
  if [ -z "${UTIL_80G_ST:-}" ] || [ -z "${UTIL_80G_IEX:-}" ]; then
    read -r _auto_st _auto_iex < <("$VLLM_PY" -c '
import subprocess
try:
    mib = float(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
    gib = mib / 1024.0
except Exception:
    gib = 80.0
st = min(0.88, max(0.255, round(69.0 / gib, 3)))
# Policy I-exact 4/2 allocates 1.5x KV pool: weight(~23 GiB) + 1.5*(util*gib - 23) <= 74 => util <= (23 + 51/1.5)/gib = 57/gib
iex = min(0.76, max(0.215, round(57.0 / gib, 3)))
print(f"{st} {iex}")
')
    UTIL_80G_ST="${UTIL_80G_ST:-$_auto_st}"
    UTIL_80G_IEX="${UTIL_80G_IEX:-$_auto_iex}"
  fi
  launch_arm 0 8000 "$UTIL_80G_ST"  135000 native     4 4 "" "" noapc "$OUT/vllm_logs/s2b_orig44_80g.log" 1
  launch_arm 1 8001 "$UTIL_80G_ST"  135000 loopbridge 4 2 "${CKPT_ROOT}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt" anchored noapc     "$OUT/vllm_logs/s2b_lb42_st_80g.log" 1
  NO_AUTO_CAP=1 launch_arm 2 8002 "$UTIL_80G_IEX"  24576 loopbridge 4 2 "${CKPT_ROOT}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt" anchored inc_exact "$OUT/vllm_logs/s2b_lb42_iex_80g.log" 1
  wait_port_list "step2b_80g" 8000 8001 8002

  # Capture exact live nvidia-smi + vLLM KV/shadow telemetry BEFORE & DURING serving
  "$VLLM_PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from inkling.bench_systems_hero import parse_vllm_log_vram, query_nvidia_smi_mem
out = Path(sys.argv[1])
mem = query_nvidia_smi_mem()
audit = {}
for g, name, log in [
    (0, "orig_4_4_80g", out / "vllm_logs/s2b_orig44_80g.log"),
    (1, "lb_4_2_st_80g", out / "vllm_logs/s2b_lb42_st_80g.log"),
    (2, "lb_4_2_iex_80g", out / "vllm_logs/s2b_lb42_iex_80g.log"),
]:
    v = parse_vllm_log_vram(str(log))
    v["nvidia_smi_startup_mib"] = mem.get(g)
    v["nvidia_smi_startup_gib"] = round(mem.get(g, 0) / 1024.0, 2)
    audit[name] = v
(out / "cap_80g/vram_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print("80GB_VRAM_AUDIT:", json.dumps(audit, indent=2), flush=True)
PY

  REGIMES_80G_ST="4096:1:256,4096:8:256,4096:32:256,65536:1:256,65536:2:256,131072:1:256"
  REGIMES_80G_IEX="4096:1:256,4096:4:256,16384:1:256"
  PIDS=()
  for spec in "0|orig_4_4_80g|${REGIMES_80G_ST}" "1|lb_4_2_st_80g|${REGIMES_80G_ST}" "2|lb_4_2_iex_80g|${REGIMES_80G_IEX}"; do
    IFS='|' read -r g name regs <<< "$spec"
    "$VLLM_PY" -m inkling.bench_vllm_timing --label "$name" --url "http://127.0.0.1:$((8000+g))" --model "$M_VL" \
      --prompt-source "$PROMPT_SRC" --regimes "$regs" --repeats 2 --seed 42 \
      --output "$OUT/cap_80g/${name}.json" > "$OUT/vllm_logs/s2b_client_${name}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
  wait_gpus_empty
  echo "[$(date +%H:%M:%S)] === STEP 2B DONE ==="
fi

# =============================================================================
# STEP 3 (~35 min, 8 GPUs): MRCR v2 8-needle Capacity Decay Curve (32K..256K)
# Anchored to existing official 512K avg@4 in eval_official_align_topp1.json!
# =============================================================================
if [ ! -f "$MRCR_DATA/manifest.json" ]; then
  echo "[$(date +%H:%M:%S)] === Preparing MRCR v2 multi-length bins (16K..256K) ==="
  "${PREP_PY:-${VLLM_PY}}" -m inkling.prepare_mrcr_decay --model-path "$M_VL" --raw-dir "$RAW_DIR" --output "$MRCR_DATA"
fi

URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"
MRCR_BENCHES="mrcr_8n_16k_32k mrcr_8n_32k_64k mrcr_8n_64k_128k mrcr_8n_128k_256k"

run_mrcr_decay_arm() {
  local label="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6"
  local out_dir="$OUT/mrcr_decay/${label}"
  mkdir -p "$out_dir"
  local done_all=1
  for b in $MRCR_BENCHES; do
    local need=200
    [ "$b" = "mrcr_8n_16k_32k" ] && need=196
    if [ ! -f "$out_dir/${b}.jsonl" ] || [ "$(wc -l < "$out_dir/${b}.jsonl")" -lt "$need" ]; then
      done_all=0
    fi
  done
  if [ "$done_all" -eq 1 ]; then
    echo "[$(date +%H:%M:%S)] SKIP MRCR decay (complete): ${label}"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] === STEP 3 MRCR Decay (top_p=1.0 avg@2): ${label} (${m}/${n}) ==="
  wait_gpus_empty
  for g in 0 1 2 3 4 5 6 7; do
    launch_arm "$g" "$((8000+g))" 0.92 368640 "$mode" "$m" "$n" "$ckpt" "$pairing" noapc "$OUT/vllm_logs/s3_${label}_g${g}.log"
  done
  wait_port_list "s3_${label}" 8000 8001 8002 8003 8004 8005 8006 8007
  "$VLLM_PY" -u -m inkling.eval_vllm \
    --urls $URLS --model "$M_VL" --data "$MRCR_DATA" --output "$out_dir" \
    --benches $MRCR_BENCHES \
    --temperature 1.0 --top-p 1.0 --n-samples 2 --seed 42 --concurrency 48 \
    --max-new-tokens-map "mrcr_8n_16k_32k=32768,mrcr_8n_32k_64k=32768,mrcr_8n_64k_128k=32768,mrcr_8n_128k_256k=65536"
  wait_gpus_empty
}

run_mrcr_decay_arm vl_orig_4_4         native     4 4 "" ""
run_mrcr_decay_arm vl_orig_2_2         native     2 2 "" ""
run_mrcr_decay_arm vl_lb_4_2_onpolicy  loopbridge 4 2 "${CKPT_ROOT}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt" anchored
run_mrcr_decay_arm vl_orig_1_1         native     1 1 "" ""
# Note: Fig 16's 16K-512K MRCR decay archive (`eval_mrcr_capacity_decay.json`) evaluated controlled v3
# (`loopbridge-4x1-24m`, 31.9% at 512K); swap to `loopbridge-4x1-v8-hybrid-24m` for the promoted v8 checkpoint (36.8% at 512K).
run_mrcr_decay_arm vl_lb_4_1           loopbridge 4 1 "${CKPT_ROOT}/loopbridge-4x1-24m/checkpoint-24m.pt"           tail

echo "[$(date +%H:%M:%S)] === ALL PARETO FRONTIER SUITE STEPS COMPLETE! ==="
