#!/usr/bin/env bash
# Reproduce Table 28 / Fig 1b / Fig 6 isolated 8-GPU single-GPU live vLLM systems & physical VRAM hero matrix.
# All 8 arms run simultaneously on dedicated GPUs 0..7 with identical max-model-len=262144, enable-prefix-caching,
# max-num-batched-tokens=16384, and --no-enable-extensible-kv-cache (gpu_util=0.55; LB 4/3 auto-capped at 0.52).
# Usage:
#   MODEL_VL=/path/to/tml-d24-varloop DATA_EVAL=./eval_official_exact CKPT_DIR=./checkpoints/tml-d24-varloop \
#     bash inkling/scripts/run_b300_systems_hero.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_VL="${MODEL_VL:?Set MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}"
DATA_EVAL="${DATA_EVAL:?Set DATA_EVAL to eval_official_exact directory}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to downloaded yanghu819/LoopBridge or torushy/LoopBridge (or its tml-d24-varloop subdir)}"
[[ -d "${CKPT_DIR}/tml-d24-varloop" ]] && CKPT_DIR="${CKPT_DIR}/tml-d24-varloop"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/bench_b300_hero}"
VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
GPU_UTIL="${GPU_UTIL:-0.55}"

mkdir -p "${OUT_DIR}/logs"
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

for k in 1 2 3 4; do
  g=$((k - 1))
  CUDA_VISIBLE_DEVICES=$g "${VLLM_BIN}" serve "${MODEL_VL}" \
    --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 262144 --gpu-memory-utilization "${GPU_UTIL}" \
    --hf-overrides "{\"text_config\":{\"loop_config\":{\"num_passes\":3,\"core_start\":6,\"core_end\":18,\"gate_rank\":64,\"is_varloop\":true},\"loop_num_passes\":${k}}}" \
    --enable-prefix-caching --max-num-batched-tokens 16384 --no-enable-extensible-kv-cache \
    >"${OUT_DIR}/logs/hero_vl_orig_${k}_${k}.log" 2>&1 &
  SERVER_PIDS+=($!)
done

# Note: loopbridge-4x1-v8-hybrid-24m and loopbridge-4x1-24m share identical merged-LoRA decode graph & latency.
CUDA_VISIBLE_DEVICES=4 "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
  --model "${MODEL_VL}" --mode loopbridge --m 4 --n 1 \
  --checkpoint "${CKPT_DIR}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt" --pass-pairing tail \
  --multi-turn-policy inc_exact --enable-prefix-caching \
  --port 8004 --max-model-len 262144 --gpu-memory-utilization "${GPU_UTIL}" \
  >"${OUT_DIR}/logs/hero_vl_lb_4_1.log" 2>&1 &
SERVER_PIDS+=($!)

CUDA_VISIBLE_DEVICES=5 "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
  --model "${MODEL_VL}" --mode loopbridge --m 4 --n 2 \
  --checkpoint "${CKPT_DIR}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt" --pass-pairing anchored \
  --multi-turn-policy inc_exact --enable-prefix-caching \
  --port 8005 --max-model-len 262144 --gpu-memory-utilization "${GPU_UTIL}" \
  >"${OUT_DIR}/logs/hero_vl_lb_4_2_kv.log" 2>&1 &
SERVER_PIDS+=($!)

CUDA_VISIBLE_DEVICES=6 "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
  --model "${MODEL_VL}" --mode loopbridge --m 4 --n 3 \
  --checkpoint "${CKPT_DIR}/loopbridge-4x3-kvonly-12m/checkpoint-12m.pt" --pass-pairing anchored \
  --multi-turn-policy inc_exact --enable-prefix-caching \
  --port 8006 --max-model-len 262144 --gpu-memory-utilization "${GPU_UTIL}" \
  >"${OUT_DIR}/logs/hero_vl_lb_4_3_kv.log" 2>&1 &
SERVER_PIDS+=($!)

CUDA_VISIBLE_DEVICES=7 "${VLLM_PY}" -m inkling.vllm_loopbridge serve \
  --model "${MODEL_VL}" --mode loopbridge --m 4 --n 2 \
  --checkpoint "${CKPT_DIR}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt" --pass-pairing anchored \
  --multi-turn-policy inc_exact --enable-prefix-caching \
  --port 8007 --max-model-len 262144 --gpu-memory-utilization "${GPU_UTIL}" \
  >"${OUT_DIR}/logs/hero_vl_lb_4_2_onpolicy.log" 2>&1 &
SERVER_PIDS+=($!)

deadline=$((SECONDS + 600))
for g in 0 1 2 3 4 5 6 7; do
  until curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; do
    if ! kill -0 "${SERVER_PIDS[$g]}" 2>/dev/null; then
      echo "ERROR: hero vLLM on GPU ${g} exited prematurely; inspect ${OUT_DIR}/logs/" >&2
      exit 1
    fi
    if (( SECONDS >= deadline )); then
      echo "ERROR: timed out waiting for http://127.0.0.1:$((8000+g))/health" >&2
      exit 1
    fi
    sleep 2
  done
done

cat >"${OUT_DIR}/arms.json" <<JSON
[
  {"name": "vl_orig_1_1",       "gpu": 0, "url": "http://127.0.0.1:8000", "mode": "orig",       "m": 1, "n": 1, "policy": "apc",       "log": "${OUT_DIR}/logs/hero_vl_orig_1_1.log"},
  {"name": "vl_orig_2_2",       "gpu": 1, "url": "http://127.0.0.1:8001", "mode": "orig",       "m": 2, "n": 2, "policy": "apc",       "log": "${OUT_DIR}/logs/hero_vl_orig_2_2.log"},
  {"name": "vl_orig_3_3",       "gpu": 2, "url": "http://127.0.0.1:8002", "mode": "orig",       "m": 3, "n": 3, "policy": "apc",       "log": "${OUT_DIR}/logs/hero_vl_orig_3_3.log"},
  {"name": "vl_orig_4_4",       "gpu": 3, "url": "http://127.0.0.1:8003", "mode": "orig",       "m": 4, "n": 4, "policy": "apc",       "log": "${OUT_DIR}/logs/hero_vl_orig_4_4.log"},
  {"name": "vl_lb_4_1",         "gpu": 4, "url": "http://127.0.0.1:8004", "mode": "loopbridge", "m": 4, "n": 1, "policy": "inc_exact", "log": "${OUT_DIR}/logs/hero_vl_lb_4_1.log"},
  {"name": "vl_lb_4_2_kv",      "gpu": 5, "url": "http://127.0.0.1:8005", "mode": "loopbridge", "m": 4, "n": 2, "policy": "inc_exact", "log": "${OUT_DIR}/logs/hero_vl_lb_4_2_kv.log"},
  {"name": "vl_lb_4_3_kv",      "gpu": 6, "url": "http://127.0.0.1:8006", "mode": "loopbridge", "m": 4, "n": 3, "policy": "inc_exact", "log": "${OUT_DIR}/logs/hero_vl_lb_4_3_kv.log"},
  {"name": "vl_lb_4_2_onpolicy","gpu": 7, "url": "http://127.0.0.1:8007", "mode": "loopbridge", "m": 4, "n": 2, "policy": "inc_exact", "log": "${OUT_DIR}/logs/hero_vl_lb_4_2_onpolicy.log"}
]
JSON

"${VLLM_PY}" -u -m inkling.bench_b300_hero \
  --arms-json "${OUT_DIR}/arms.json" \
  --model "${MODEL_VL}" \
  --data "${DATA_EVAL}" \
  --output "${OUT_DIR}/eval_b300_systems_hero.json" \
  --max-wall-s 720
