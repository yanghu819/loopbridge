#!/usr/bin/env bash
# End-to-end sanitized reproduction commands for LoopBridge x SWE-bench Verified.
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LB_LOSS_CHUNK_SIZE=256
export LB_MLP_CHUNK_SIZE=2048
export VLLM_NO_USAGE_STATS=1

step_build_prefixes() {
  python3 inkling/swebench/build_agentic_data.py \
    --zgcm-dir ./data/raw_zgcm \
    --v8-hybrid-jsonl ./data/train_varloop_v8_hybrid_t4.jsonl \
    --swebench-jsonl ./data/swe_bench_verified.jsonl \
    --model-path ./TML-d24-varloop-research \
    --out-dir ./data/mix_agentic_v9b \
    --target-agentic-tokens 14000000 \
    --target-general-tokens 14000000 \
    --max-total-tokens 50000 \
    --seed 42
}

step_rollout_onpolicy() {
  python3 inkling/swebench/generate_onpolicy_suffixes.py \
    --source-jsonl ./data/mix_agentic_v9b/train.jsonl \
    --output-jsonl ./data/mix_agentic_v10_onpolicy/train.jsonl \
    --swebench-jsonl ./data/swe_bench_verified.jsonl \
    --urls http://127.0.0.1:8000 \
    --model ./TML-d24-varloop-research \
    --target-agentic-tokens 6500000 \
    --general-ratio 1.0 \
    --concurrency 32 \
    --max-suffix-tokens 2048
}

step_train_lb_v10() {
  torchrun --standalone --nproc_per_node=8 -m inkling.swebench.train_chunked_jsd_oom \
    --model-path ./TML-d24-varloop-bf16-text \
    --data ./data/mix_agentic_v10_onpolicy/train.jsonl \
    --output ./checkpoints/lb_4_1_agent_v10 \
    --init-ckpt ./checkpoints/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt \
    --micro 1 --global-batch 32 --length-bucket \
    --mode loopbridge --cells 4x1 --teacher-passes 4 --pass-pairing tail \
    --planned-tokens 11000000 --stop-tokens 11000000 --save-every-m 2,4,6,8,10,11 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.30 \
    --peak-lr 5e-5 --min-lr 5e-6 --seed 41847
}

step_train_distilled_1_1() {
  torchrun --standalone --nproc_per_node=8 -m inkling.swebench.train_chunked_jsd_oom \
    --model-path ./TML-d24-varloop-bf16-text \
    --data ./data/train_varloop_v8_hybrid_t4.jsonl \
    --output ./checkpoints/distilled_1_1_35m/stage1 \
    --micro 1 --global-batch 32 --length-bucket \
    --mode distilled --cells 1x1 --teacher-passes 4 --pass-pairing tail \
    --planned-tokens 24000000 --stop-tokens 24000000 --save-every-m 4,8,12,16,20,24 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.30 \
    --gradient-checkpointing --peak-lr 1.5e-4 --min-lr 1.5e-5 --seed 31847

  torchrun --standalone --nproc_per_node=8 -m inkling.swebench.train_chunked_jsd_oom \
    --model-path ./TML-d24-varloop-bf16-text \
    --data ./data/mix_agentic_v10_onpolicy/train.jsonl \
    --output ./checkpoints/distilled_1_1_35m/stage2 \
    --init-ckpt ./checkpoints/distilled_1_1_35m/stage1/checkpoint-24m.pt \
    --micro 1 --global-batch 32 --length-bucket \
    --mode distilled --cells 1x1 --teacher-passes 4 --pass-pairing tail \
    --planned-tokens 11000000 --stop-tokens 11000000 --save-every-m 1,2,3,4,5,6,7,8,9,10,11 \
    --lora-rank 128 --kv-map-layers global --freeze-sink --jsd-beta 0.30 \
    --gradient-checkpointing --peak-lr 5e-5 --min-lr 5e-6 --seed 41847
}

step_serve_orig() {
  local passes="${1:-3}"
  vllm serve ./TML-d24-varloop-research --tensor-parallel-size 1 --port 8000 \
    --max-model-len 262144 --gpu-memory-utilization 0.90 --enable-prefix-caching \
    --max-num-batched-tokens 16384 \
    --hf-overrides "{\"text_config\":{\"loop_config\":{\"num_passes\":3,\"core_start\":6,\"core_end\":18,\"gate_rank\":64,\"is_varloop\":true},\"loop_num_passes\":${passes}}}"
}

step_serve_distilled_1_1() {
  python3 -m inkling.vllm_loopbridge serve --model ./TML-d24-varloop-research \
    --mode distilled --m 1 --n 1 \
    --checkpoint ./checkpoints/distilled_1_1_35m/stage2/checkpoint-11m.pt \
    --multi-turn-policy d0 --enable-prefix-caching --gpu-memory-utilization 0.90 \
    --port 8000 --max-model-len 262144
}

step_serve_lb_4_1() {
  local ckpt="${1:-./checkpoints/lb_4_1_agent_v10/checkpoint-11m.pt}"
  python3 inkling/swebench/vllm_loopbridge_dualgraph.py serve --model ./TML-d24-varloop-research \
    --loopbridge-repo . \
    --mode loopbridge --m 4 --n 1 --pass-pairing tail --adaptive-ctx-threshold 1000000000 \
    --checkpoint "${ckpt}" \
    --port 8000 --max-model-len 262144
}

step_gold_smoke() {
  local oci_args=()
  [[ -d ./oci_ghcr ]] && oci_args=(--oci-cache-dir ./oci_ghcr)
  python3 inkling/swebench/eval_swebench_minimal.py --mode gold_smoke --subset gold3 \
    --dataset-jsonl ./data/swe_bench_verified.jsonl \
    --rootfs-dir ./rootfs_cache "${oci_args[@]}" \
    --output ./runs/gold_smoke
}

# Usage (after starting the matching server on port 8000):
#   step_eval_swebench orig_3_3 42
#   step_eval_swebench distilled_1_1_35m 42
#   step_eval_swebench lb_4_1_stage1 42
#   for s in 42 43 44; do step_eval_swebench lb_4_1_stage2 "$s"; done
step_eval_swebench() {
  local arm_tag="${1:-lb_4_1_stage2}"
  local seed="${2:-42}"
  if [[ "${arm_tag}" =~ ^[0-9]+$ && $# -eq 1 ]]; then
    echo "ERROR: pass <arm_tag> [seed], e.g.: step_eval_swebench lb_4_1_stage2 ${arm_tag}" >&2
    return 2
  fi
  local arm_run="${arm_tag}_s${seed}"
  local out_dir="./runs/full500_s250/${arm_run}"
  local oci_args=()
  [[ -d ./oci_ghcr ]] && oci_args=(--oci-cache-dir ./oci_ghcr)

  if ! python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("gate_passed") is True and d.get("n_total")==3 else 1)' ./runs/gold_smoke/gold_smoke_summary.json 2>/dev/null; then
    step_gold_smoke
  fi

  python3 inkling/swebench/eval_swebench_minimal.py --mode eval --skip-grade \
    --arm-name "${arm_run}" \
    --model ./TML-d24-varloop-research \
    --dataset-jsonl ./data/swe_bench_verified.jsonl \
    --rootfs-dir ./rootfs_cache "${oci_args[@]}" \
    --subset full --max-steps 250 --max-context-tokens 245760 \
    --temperature 1.0 --top-p 1.0 --reasoning-effort high --seed "${seed}" \
    --urls http://127.0.0.1:8000 --output "${out_dir}"

  python3 inkling/swebench/eval_swebench_minimal.py --mode grade \
    --arm-name "${arm_run}" \
    --dataset-jsonl ./data/swe_bench_verified.jsonl \
    --rootfs-dir ./rootfs_cache "${oci_args[@]}" \
    --output "${out_dir}"
}

step_verify_metrics() {
  python3 inkling/swebench/verify_swebench_metrics.py \
    --csv inkling/results/swebench/swebench_per_item_baselines.csv inkling/results/swebench/swebench_per_item_loopbridge.csv \
    --dev50 inkling/results/swebench/dev50_ids.json
}

echo "Functions ready: step_build_prefixes step_rollout_onpolicy step_train_lb_v10 step_train_distilled_1_1 step_serve_orig step_serve_distilled_1_1 step_serve_lb_4_1 step_gold_smoke step_eval_swebench step_verify_metrics"
