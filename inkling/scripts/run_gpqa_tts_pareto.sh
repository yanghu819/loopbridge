#!/usr/bin/env bash
# Portable 8-GPU launcher for Experiment 1:
# Test-Time Scaling x LoopBridge on GPQA Diamond (N=198):
#   1) Continuous Effort Scaling: reasoning_effort = low (0.2), medium (0.7), high (0.9) [T=1.0, top_p=1.0, avg@4, seed=42]
#   2) Parallel Majority-Vote Scaling: extra high-effort avg@4 (seed=142) combined with official seed=42 avg@4 -> avg@8 (exact unbiased Maj@1..8)
#
# Usage:
#   M_VL=/path/to/TML-d24-varloop CKPT_ROOT=/path/to/checkpoints OUT_ROOT=./eval_gpqa_tts bash inkling/scripts/run_gpqa_tts_pareto.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

VLLM_PY="${VLLM_PY:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
M_VL="${M_VL:-${MODEL_VL:?Set M_VL or MODEL_VL to local ThinkingMachines/tml-d24-varloop directory}}"
DATA_ORIG="${DATA_ORIG:-${REPO_ROOT}/eval_official_exact}"
DATA_TTS="${DATA_TTS:-${REPO_ROOT}/eval_gpqa_tts_data}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/eval_gpqa_tts}"
CKPT_ROOT="${CKPT_ROOT:-${CKPT_DIR:-${REPO_ROOT}/checkpoints/tml-d24-varloop}}"
[[ -d "${CKPT_ROOT}/tml-d24-varloop" ]] && CKPT_ROOT="${CKPT_ROOT}/tml-d24-varloop"
RUNS_ROOT="${RUNS_ROOT:-${REPO_ROOT}/runs}"
LOG_DIR="${LOG_DIR:-${OUT_ROOT}/vllm_logs}"
URLS="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"

resolve_ckpt() {
  local p1="$1" p2="$2"
  if [ -f "$p1" ]; then echo "$p1"
  elif [ -f "$p2" ]; then echo "$p2"
  else echo "ERROR: checkpoint not found: $p1 or $p2" >&2; exit 1
  fi
}

mkdir -p "$DATA_TTS" "$OUT_ROOT" "$LOG_DIR"

echo "[$(date +%H:%M:%S)] === Preparing exact GPQA Diamond low (0.2) & medium (0.7) splits ==="
"$VLLM_PY" - "$M_VL" "$DATA_ORIG/gpqa_diamond_high.jsonl" "$DATA_TTS" <<'PYEOF'
import json, os, sys
from transformers import AutoTokenizer

model_path, src_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

def effort_prefix_ids(eff: str):
    s = tok.apply_chat_template([{"role": "user", "content": "MARKER_X"}], tokenize=False, add_generation_prompt=True, reasoning_effort=eff)
    prefix = s.split("MARKER_X")[0]
    return tok.encode(prefix, add_special_tokens=False)

pref_high = effort_prefix_ids("high")
pref_med = effort_prefix_ids("medium")
pref_low = effort_prefix_ids("low")
print(f"Prefix lens: low={len(pref_low)}, medium={len(pref_med)}, high={len(pref_high)}")

rows = [json.loads(line) for line in open(src_path)]
assert len(rows) == 198, f"Expected 198 GPQA rows, got {len(rows)}"

for name, pref in [("gpqa_diamond_low", pref_low), ("gpqa_diamond_medium", pref_med)]:
    out_p = os.path.join(out_dir, f"{name}.jsonl")
    with open(out_p, "w") as f:
        for r in rows:
            pids = r["prompt_ids"]
            assert pids[:len(pref_high)] == pref_high, f"Prefix mismatch on {r['id']}"
            nr = dict(r)
            nr["prompt_ids"] = pref + pids[len(pref_high):]
            f.write(json.dumps(nr) + "\n")
    print(f"Wrote {out_p} ({len(rows)} rows)")

# Symlink gpqa_diamond_high.jsonl for convenience (resolve absolute path so relative DATA_ORIG works)
hi_link = os.path.join(out_dir, "gpqa_diamond_high.jsonl")
src_abs = os.path.abspath(src_path)
if os.path.lexists(hi_link):
    os.unlink(hi_link)
os.symlink(src_abs, hi_link)
PYEOF

SERVER_PIDS=()
kill_vllm() {
  for pid in "${SERVER_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  SERVER_PIDS=()
  sleep 2
}
trap kill_vllm EXIT

wait_ports() {
  local label="$1"
  local deadline=$((SECONDS + 480))
  for g in 0 1 2 3 4 5 6 7; do
    until curl -sf "http://127.0.0.1:$((8000+g))/health" >/dev/null 2>&1; do
      if [ -n "${SERVER_PIDS[$g]:-}" ] && ! kill -0 "${SERVER_PIDS[$g]}" 2>/dev/null; then
        echo "ERROR: ${label} vLLM server on GPU ${g} exited prematurely; inspect ${LOG_DIR}/tts_${label}_gpu${g}.log" >&2
        exit 1
      fi
      if (( SECONDS >= deadline )); then
        echo "ERROR: timed out waiting for ${label} GPU ${g}" >&2
        exit 1
      fi
      sleep 2
    done
    echo "[$(date +%H:%M:%S)] ${label} GPU $g READY"
  done
}

run_tts_arm() {
  local label="$1" mode="$2" m="$3" n="$4" ckpt="$5" pairing="$6"
  local out_lm="$OUT_ROOT/${label}/effort_s42"
  local out_h2="$OUT_ROOT/${label}/high_s142"
  mkdir -p "$out_lm" "$out_h2"

  local c_low=0 c_med=0 c_hi2=0
  [ -f "$out_lm/gpqa_diamond_low.jsonl" ] && c_low=$(wc -l < "$out_lm/gpqa_diamond_low.jsonl")
  [ -f "$out_lm/gpqa_diamond_medium.jsonl" ] && c_med=$(wc -l < "$out_lm/gpqa_diamond_medium.jsonl")
  [ -f "$out_h2/gpqa_diamond_high.jsonl" ] && c_hi2=$(wc -l < "$out_h2/gpqa_diamond_high.jsonl")
  if [ "$c_low" -ge 792 ] && [ "$c_med" -ge 792 ] && [ "$c_hi2" -ge 792 ]; then
    echo "[$(date +%H:%M:%S)] SKIP (complete): ${label}"
    return 0
  fi

  echo "[$(date +%H:%M:%S)] === GPQA TTS (low/med s42 + high s142): ${label} (${m}/${n}, ${mode}) ==="
  kill_vllm
  if [ "$mode" = "native" ]; then
    for g in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$g "$VLLM_BIN" serve "$M_VL" \
        --tensor-parallel-size 1 --port $((8000+g)) --max-model-len 147456 --gpu-memory-utilization 0.90 \
        --max-num-batched-tokens 16384 --no-enable-prefix-caching \
        --hf-overrides "{\"text_config\": {\"loop_config\": {\"num_passes\": 3, \"core_start\": 6, \"core_end\": 18, \"gate_rank\": 64, \"is_varloop\": true}, \"loop_num_passes\": ${m}}}" \
        > "$LOG_DIR/tts_${label}_gpu${g}.log" 2>&1 &
      SERVER_PIDS+=($!)
    done
  else
    local extra=()
    [ -n "$ckpt" ] && extra+=(--checkpoint "$ckpt")
    [ -n "$pairing" ] && extra+=(--pass-pairing "$pairing")
    for g in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$g "$VLLM_PY" -m inkling.vllm_loopbridge serve \
        --model "$M_VL" --mode "$mode" --m "$m" --n "$n" "${extra[@]}" \
        --port $((8000+g)) --max-model-len 147456 --gpu-memory-utilization 0.90 \
        > "$LOG_DIR/tts_${label}_gpu${g}.log" 2>&1 &
      SERVER_PIDS+=($!)
    done
  fi
  wait_ports "tts_${label}"

  if [ "$c_low" -lt 792 ] || [ "$c_med" -lt 792 ]; then
    "$VLLM_PY" -u -m inkling.eval_vllm \
      --urls $URLS --model "$M_VL" --data "$DATA_TTS" --output "$out_lm" \
      --benches gpqa_diamond_low gpqa_diamond_medium \
      --temperature 1.0 --top-p 1.0 --n-samples 4 --seed 42 --concurrency 64 \
      --max-new-tokens-map "gpqa_diamond_low=131072,gpqa_diamond_medium=131072"
  fi
  if [ "$c_hi2" -lt 792 ]; then
    # Second 4-sample high-effort batch (seed 142); note eval_vllm numbers samples #s0..#s3 locally per run,
    # so 8-sample Maj@1..8 merges must preserve both batches (keying by batch/seed + item_id, not raw `id` alone).
    "$VLLM_PY" -u -m inkling.eval_vllm \
      --urls $URLS --model "$M_VL" --data "$DATA_TTS" --output "$out_h2" \
      --benches gpqa_diamond_high \
      --temperature 1.0 --top-p 1.0 --n-samples 4 --seed 142 --concurrency 64 \
      --max-new-tokens-map "gpqa_diamond_high=131072"
  fi
  kill_vllm
}

CKPT_42_KV=$(resolve_ckpt "${CKPT_ROOT}/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt" "${RUNS_ROOT}/vl_lb_4_2_kvonly_12m/checkpoint-12m.pt")
CKPT_42_LORA=$(resolve_ckpt "${CKPT_ROOT}/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt" "${RUNS_ROOT}/vl_lb_4_2_onpolicy_24m/checkpoint-24m.pt")
# Fig 18(a) flagship LB 4/1 (+LoRA) uses promoted v8 hybrid JSD (79.55% Maj@8); controlled v3 is loopbridge-4x1-24m
CKPT_41_V8_LORA=$(resolve_ckpt "${CKPT_ROOT}/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt" "${RUNS_ROOT}/vl_lb_4_1_v8_hybrid_jsd03/checkpoint-24m.pt")

run_tts_arm vl_orig_4_4       native     4 4 ""                  ""
run_tts_arm vl_orig_2_2       native     2 2 ""                  ""
run_tts_arm vl_orig_1_1       native     1 1 ""                  ""
run_tts_arm vl_lb_4_2_kvonly  loopbridge 4 2 "$CKPT_42_KV"       anchored
run_tts_arm vl_lb_4_2_lora    loopbridge 4 2 "$CKPT_42_LORA"     anchored
run_tts_arm vl_lb_4_1_v8_lora loopbridge 4 1 "$CKPT_41_V8_LORA"  tail

echo "[$(date +%H:%M:%S)] === ALL GPQA TEST-TIME SCALING ARMS COMPLETE ==="
