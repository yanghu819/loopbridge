#!/bin/bash
# when a Lev training run finishes, read its LevBench development rows (READ = state loops at evaluation)
set -euo pipefail
NAME=$1; G=$2; R=$3
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEV_ROOT="$(cd "${LEV_ROOT:-./lev}" && pwd)"
LEV_WORK="${LEV_WORK:-/dev/shm/levwork}"
LEV_PYTHON="${LEV_PYTHON:-python3}"
LEV_EVAL="${LEV_EVAL:-${SCRIPT_DIR}/lev_rdws_eval.py}"
mkdir -p "${LEV_WORK}/rows"
until grep -q "^DONE" "${LEV_WORK}/train-$NAME.log" 2>/dev/null; do sleep 60; done
cd "$LEV_ROOT"
export HF_HOME="${HF_HOME:-${LEV_WORK}/hf}" CUDA_VISIBLE_DEVICES=$G LEV_ROOT PYTHONPATH="$LEV_ROOT" LEV_SCRIPT=scripts/depth_rows.py LEV_READ=$R
"$LEV_PYTHON" "$LEV_EVAL" --run "${LEV_WORK}/train/$NAME" --read "${LEV_WORK}/levbench-dev.jsonl" --out "${LEV_WORK}/rows/$NAME-read$R" > "${LEV_WORK}/rows/$NAME-read$R.log" 2>&1
echo DONE >> "${LEV_WORK}/rows/$NAME-read$R.log"
