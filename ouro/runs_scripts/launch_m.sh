#!/bin/bash
# usage: launch_m.sh [NUM_GPUS=4]
# Arm M: single-bank universal loop adapter (S) + a gated attention branch over the prefill's FIRST-loop prompt KV (the bank
# PLT / shared-memory looped transformers share), gate init 0 => starts exactly as S. Tests whether shallow-loop KV fixes
# S's verbatim-recall losses (RULER 4K, MATH-500 at decode 1, retrieval at write >= 3). 48M tokens on GPUS (reserved), then
# RULER 4K/8K/16K (520) for M41 M11 M42 M22 M43 M33, MATH-500 + GSM8K full + MMLU full for M41 M11 M42 on the dispatcher.
# NEED GPUs are claimed one by one as they become idle (each is reserved from the dispatcher the moment it is claimed).
# Run queued evals in $R/jobs.txt with: "$SCRIPTS_DIR/grid_worker.sh" <GPU> "$R/jobs.txt"
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEED=${1:-4}; M="${M:-/dev/shm/big-small-ouro}"; R=$M/runs; mkdir -p "$R" && cd "$R"; N=X26-M-universal
got=""
while [ $(echo $got | wc -w) -lt $NEED ]; do
  for g in 0 1 2 3 4 5 6 7; do
    [ $(echo $got | wc -w) -ge $NEED ] && break
    echo " $got " | grep -q " $g " && continue
    grep -qw $g /dev/shm/reserved_gpus 2>/dev/null && continue
    if [ "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; then got="$got $g"; echo " $g" >> /dev/shm/reserved_gpus; fi
  done
  sleep 30
done
GPUS=$(echo $got | tr " " ",")
echo "$(date +%T) $N on $GPUS"
[ -f $R/$N/TRAIN_DONE ] || DATA=$M/mix-data-48m "$SCRIPTS_DIR/run_mix2.sh" $N M $GPUS 29811 48000000 --micro 1 || exit 1
[ -f /dev/shm/reserved_gpus ] && for g in ${GPUS//,/ }; do sed -i "s/\b$g\b//" /dev/shm/reserved_gpus; done
CK=$R/$N/checkpoint-48m.pt
{ for c in M41 M11 M42 M22 M43 M33; do
    echo "MODEL=$M/model-2.6b DATA=$M/bench BENCHES='ruler4k ruler8k ruler16k' BATCH=24576 OURO_NO_CUDNN_SDP=1 \"$SCRIPTS_DIR/bench3.sh\" X26-${c}f $c $CK \$GPU 1"; done
  for c in M41 M11 M42; do MA="path=$M/model-2.6b,condition=$c,checkpoint=$CK,max_length=16384"
    echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU o26x-$c-math - \"$MA\" \"--tasks minerva_math500\""
    echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU X26-$c-gsmfull - \"$MA\" \"--tasks gsm8k_cot --num_fewshot 3\""
    echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU X26-$c-mmlufull - \"$MA\" \"--tasks mmlu --num_fewshot 5\""; done; } | flock jobs.txt.lock tee -a jobs.txt > /dev/null
echo "$(date +%T) evals queued"
