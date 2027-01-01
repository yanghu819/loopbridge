#!/bin/bash
# Continue Lev's LoRA under the untied forward (state: READ prefill loops; branches: 1..4 loops reading the state's last-loop KV)
set -euo pipefail
M=$1; BASE=$2; REV=$3; G=$4; STEPS=$5; OUT=$6; READ=${7:-4}; SEED=${8:-0}
[[ "$OUT" = /* ]] || OUT="$(pwd)/$OUT"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEV_ROOT="$(cd "${LEV_ROOT:-./lev}" && pwd)"
LEV_WORK="${LEV_WORK:-/dev/shm/levwork}"
LEV_PYTHON="${LEV_PYTHON:-python3}"
LEV_EVAL="${LEV_EVAL:-${SCRIPT_DIR}/lev_rdws_eval.py}"
cd "$LEV_ROOT"
export HF_HOME="${HF_HOME:-${LEV_WORK}/hf}" CUDA_VISIBLE_DEVICES=$G LEV_ROOT PYTHONPATH="$LEV_ROOT" LEV_MODULE=kev.train LEV_READ=$READ
"$LEV_PYTHON" "$LEV_EVAL" --base $BASE --base_revision $REV --data "${LEV_WORK}/s31.jsonl" \
  --init_from "${LEV_WORK}/$M" --out "$OUT" --lora 16 --lr 1e-4 --epochs ${EPOCHS:-1} --batch 8 --accum 8 --dtype bf16 --checkpointing 1 \
  --device cuda --length_sort 1 --max_state 5120 --p_none_pair 0.25 --max_steps $STEPS --seed $SEED
echo DONE
