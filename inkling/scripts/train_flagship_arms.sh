#!/usr/bin/env bash
# Reproduce flagship 26.4B VarLoop LoopBridge adapter training (8x NVIDIA GPU).
# Download & extract datasets first (Hugging Face or ModelScope mirror):
#   hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./data_ms
#   # or: modelscope download --dataset torushy/LoopBridge-Data --local_dir ./data_ms
#   for f in ./data_ms/*.tar.gz; do tar -xzf "$f" -C ./data_ms; done
# Usage:
#   MODEL_VL=/path/to/tml-d24-varloop DATA_DIR=./data_ms OUT_DIR=./runs bash inkling/scripts/train_flagship_arms.sh [arm]
#   arm in: all | 4_3_kv | 4_2_kv | 4_2_onpolicy | 4_1 | 4_1_v8 | 4_1_agent_v10 | distilled_1_1_35m | 4_2_v7_vonly | 4_3_v8_vonly | 5_3_kv | 4_3_onpolicy | univ_nosynth | 3_1
#
# Output dir -> HF (`yanghu819/LoopBridge/tml-d24-varloop/`) / ModelScope (`torushy/LoopBridge/tml-d24-varloop/`) directory mapping:
#   vl_lb_4_1_v8_hybrid_jsd03        -> loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt  (Table 3 / Stage-1 SWE LB 4/1)
#   vl_lb_4_1_agent_v10              -> queued HF upload (Table 1 Stage-2 SWE LB 4/1; warm-started from 4_1_v8 on mix_agentic_v10_onpolicy.jsonl)
#   vl_distilled_1_1_35m             -> queued HF upload (Table 1 token-matched 35M Distilled 1/1; Stage-1 24M + Stage-2 11M)
#   vl_lb_4_1_24m                    -> loopbridge-4x1-24m/checkpoint-24m.pt            (controlled v3 LB 4/1)
#   vl_lb_4_2_kvonly_12m             -> loopbridge-4x2-kvonly-12m/checkpoint-12m.pt     (Table 3 LB 4/2 r=0)
#   vl_lb_4_2_onpolicy_24m           -> loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt   (Table 3 LB 4/2 +LoRA)
#   vl_lb_4_2_v7_vonly_fkl           -> loopbridge-4x2-v7-vonly-32m/checkpoint-32m.pt   (V-only NoPE 4/2 ablation)
#   vl_lb_4_3_kvonly_12m             -> loopbridge-4x3-kvonly-12m/checkpoint-12m.pt     (Table 3 LB 4/3 r=0)
#   vl_lb_4_3_v8_vonly_fkl           -> loopbridge-4x3-v8-vonly-24m/checkpoint-24m.pt   (V-only NoPE 4/3 recovery)
#   vl_lb_4_3_onpolicy_12m           -> loopbridge-4x3-onpolicy-12m/checkpoint-12m.pt   (4/3 +LoRA control)
#   vl_lb_5_3_kvonly_12m             -> loopbridge-5x3-kvonly-12m/checkpoint-12m.pt     (OOD m=5 probe)
#   vl_lb_universal_kvonly_nosynth_18m -> loopbridge-univ-0synth-18m/checkpoint-18m.pt  (0%-synth universal r=0)
#   vl_lb_3_1_24m                    -> loopbridge-3x1-24m/checkpoint-24m.pt            (Tables 23, 24, 26--28 LB 3/1 +LoRA)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

MODEL_VL="${MODEL_VL:?Set MODEL_VL to local BF16 text-only ThinkingMachines/TML-d24-varloop weights (PyTorch training requires BF16 text-only weights, not the 19 GB quantized 4-bit/8-bit MoE + BF16 serving release)}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to directory containing LoopBridge-Data archives or extracted train_* folders}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runs}"
NPROC="${NPROC:-8}"
ARM="${1:-all}"
case "$ARM" in
  all|4_3_kv|4_2_kv|4_2_onpolicy|4_1|4_1_v8|4_1_agent_v10|distilled_1_1_35m|4_2_v7_vonly|4_3_v8_vonly|5_3_kv|4_3_onpolicy|univ_nosynth|3_1) ;;
  *)
    echo "Unknown arm: $ARM" >&2
    echo "Valid arms: all | 4_3_kv | 4_2_kv | 4_2_onpolicy | 4_1 | 4_1_v8 | 4_1_agent_v10 | distilled_1_1_35m | 4_2_v7_vonly | 4_3_v8_vonly | 5_3_kv | 4_3_onpolicy | univ_nosynth | 3_1" >&2
    exit 2
    ;;
esac

# Auto-extract ModelScope .tar.gz archives if present and not yet extracted
for spec in \
  "train-varloop-v5-onpolicy-t4.tar.gz:train_varloop_v5_onpolicy_t4" \
  "train-varloop-v5-nosynth-t4.tar.gz:train_varloop_v5_nosynth_t4" \
  "train-varloop-v8-hybrid-t4.tar.gz:train_varloop_v8_hybrid_t4" \
  "train-inkling-v3.tar.gz:train_inkling_v3"; do
  arc="${DATA_DIR}/${spec%%:*}"
  dir="${DATA_DIR}/${spec##*:}"
  if [[ ! -f "${dir}/train.jsonl" && -f "${arc}" ]]; then
    echo "Extracting ${arc} -> ${DATA_DIR} ..."
    tar -xzf "${arc}" -C "${DATA_DIR}"
  fi
done

DATA_ONPOLICY="${DATA_DIR}/train_varloop_v5_onpolicy_t4/train.jsonl"
DATA_NOSYNTH="${DATA_DIR}/train_varloop_v5_nosynth_t4/train.jsonl"
DATA_HYBRID_V8="${DATA_DIR}/train_varloop_v8_hybrid_t4/train.jsonl"
DATA_V3="${DATA_DIR}/train_inkling_v3/train.jsonl"

run_train() {
  local name="$1"; shift
  echo "=== Training ${name} ==="
  torchrun --standalone --nproc_per_node="${NPROC}" \
    -m inkling.train_inkling \
    --model-path "${MODEL_VL}" \
    --output "${OUT_DIR}/${name}" \
    --micro 1 --global-batch 32 \
    "$@"
}

if [[ "$ARM" == "all" || "$ARM" == "4_3_kv" ]]; then
  run_train vl_lb_4_3_kvonly_12m --length-bucket \
    --mode loopbridge --cells 4x3 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_ONPOLICY}" --planned-tokens 12000000 --stop-tokens 12000000 --save-every-m 6,12 \
    --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink --jsd-beta 0.0 \
    --peak-lr 1e-4 --min-lr 1e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "4_2_kv" ]]; then
  run_train vl_lb_4_2_kvonly_12m --length-bucket \
    --mode loopbridge --cells 4x2 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_ONPOLICY}" --planned-tokens 12000000 --stop-tokens 12000000 --save-every-m 6,12 \
    --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink --jsd-beta 0.0 \
    --peak-lr 1e-4 --min-lr 1e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "4_2_onpolicy" ]]; then
  run_train vl_lb_4_2_onpolicy_24m --length-bucket \
    --mode loopbridge --cells 4x2 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_ONPOLICY}" --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 12,24 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.0 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5
fi

# Historical v3 arms (4_1 and 3_1) consumed train_inkling_v3 in source order without --length-bucket (541 updates, 24,011,615 tokens).
if [[ "$ARM" == "all" || "$ARM" == "4_1" ]]; then
  run_train vl_lb_4_1_24m \
    --mode loopbridge --cells 4x1 --teacher-passes 3 --pass-pairing tail \
    --data "${DATA_V3}" --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 8,16,24 \
    --lora-rank 64 --kv-map-layers global --jsd-beta 0.0 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "5_3_kv" ]]; then
  run_train vl_lb_5_3_kvonly_12m --length-bucket \
    --mode loopbridge --cells 5x3 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_ONPOLICY}" --planned-tokens 12000000 --stop-tokens 12000000 --save-every-m 6,12 \
    --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink --jsd-beta 0.0 \
    --peak-lr 1e-4 --min-lr 1e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "4_3_onpolicy" ]]; then
  run_train vl_lb_4_3_onpolicy_12m --length-bucket \
    --mode loopbridge --cells 4x3 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_ONPOLICY}" --planned-tokens 12000000 --stop-tokens 12000000 --save-every-m 6,12 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.0 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "univ_nosynth" ]]; then
  run_train vl_lb_universal_kvonly_nosynth_18m --length-bucket \
    --mode loopbridge --cells 4x3,4x2,3x2 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_NOSYNTH}" --planned-tokens 18000000 --stop-tokens 18000000 --save-every-m 6,12,18 \
    --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink --jsd-beta 0.0 \
    --peak-lr 1e-4 --min-lr 1e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "3_1" ]]; then
  run_train vl_lb_3_1_24m \
    --mode loopbridge --cells 3x1 --teacher-passes 3 --pass-pairing tail \
    --data "${DATA_V3}" --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 8,16,24 \
    --lora-rank 64 --kv-map-layers global --jsd-beta 0.0 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "4_1_v8" ]]; then
  run_train vl_lb_4_1_v8_hybrid_jsd03 --length-bucket \
    --mode loopbridge --cells 4x1 --teacher-passes 4 --pass-pairing tail \
    --data "${DATA_HYBRID_V8}" --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 16,24 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.30 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "4_2_v7_vonly" ]]; then
  run_train vl_lb_4_2_v7_vonly_fkl --length-bucket \
    --mode loopbridge --cells 4x2 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_ONPOLICY}" --planned-tokens 32000000 --stop-tokens 32000000 --save-every-m 24,32 \
    --lora-rank 128 --kv-map-layers global --freeze-key-maps --freeze-sink --jsd-beta 0.0 \
    --peak-lr 1.5e-4 --min-lr 1e-5
fi

if [[ "$ARM" == "all" || "$ARM" == "4_3_v8_vonly" ]]; then
  run_train vl_lb_4_3_v8_vonly_fkl --length-bucket \
    --mode loopbridge --cells 4x3 --teacher-passes 4 --pass-pairing anchored \
    --data "${DATA_HYBRID_V8}" --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 12,16,24 \
    --lora-rank 128 --kv-map-layers global --freeze-key-maps --freeze-sink --jsd-beta 0.0 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5
fi

# Stage-2 SWE-bench Verified arms (Table 1 / Appendix P.1; explicit opt-in because mix_agentic_v10_onpolicy.jsonl is queued for HF release)
if [[ "$ARM" == "4_1_agent_v10" ]]; then
  DATA_AGENT_V10="${DATA_AGENT_V10:-${DATA_DIR}/mix_agentic_v10_onpolicy.jsonl}"
  INIT_V8="${INIT_V8:-${OUT_DIR}/vl_lb_4_1_v8_hybrid_jsd03/checkpoint-24m.pt}"
  run_train vl_lb_4_1_agent_v10 --length-bucket \
    --mode loopbridge --cells 4x1 --teacher-passes 4 --pass-pairing tail \
    --data "${DATA_AGENT_V10}" --init-ckpt "${INIT_V8}" \
    --planned-tokens 11000000 --stop-tokens 11000000 --save-every-m 6,11 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.30 \
    --peak-lr 5e-5 --min-lr 5e-6 --seed 41847
fi

if [[ "$ARM" == "distilled_1_1_35m" ]]; then
  DATA_AGENT_V10="${DATA_AGENT_V10:-${DATA_DIR}/mix_agentic_v10_onpolicy.jsonl}"
  run_train vl_distilled_1_1_s1_24m --length-bucket \
    --mode distilled --cells 1x1 --teacher-passes 4 --gradient-checkpointing \
    --data "${DATA_HYBRID_V8}" --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 12,24 \
    --lora-rank 128 --freeze-sink --jsd-beta 0.30 \
    --peak-lr 1.5e-4 --min-lr 1.5e-5 --seed 31847
  run_train vl_distilled_1_1_35m --length-bucket \
    --mode distilled --cells 1x1 --teacher-passes 4 --gradient-checkpointing \
    --data "${DATA_AGENT_V10}" --init-ckpt "${OUT_DIR}/vl_distilled_1_1_s1_24m/checkpoint-24m.pt" \
    --planned-tokens 11000000 --stop-tokens 11000000 --save-every-m 6,11 \
    --lora-rank 128 --freeze-sink --jsd-beta 0.30 \
    --peak-lr 5e-5 --min-lr 5e-6 --seed 41847
fi
