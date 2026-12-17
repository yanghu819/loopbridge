#!/bin/bash
# usage: launch_o.sh [NUM_GPUS=4]
# Arm O: single-bank universal loop adapter (S) + self-live shared answer history (one bank for the prompt AND one
# for the answer at any (p, d): KV of a one-loop model). Trains 48M tokens on GPUS (reserved), then queues
# RULER 4K/8K/16K (O42/O22/O43/O33/O44) and MATH-500 + GSM8K + MMLU (O42/O43) on the dispatcher.
# NEED GPUs are claimed one by one as they become idle (each is reserved from the dispatcher the moment it is claimed).
# Run queued evals in $R/jobs.txt with: "$SCRIPTS_DIR/grid_worker.sh" <GPU> "$R/jobs.txt"
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEED=${1:-4}; M="${M:-/dev/shm/big-small-ouro}"; R=$M/runs; mkdir -p "$R" && cd "$R"; N=X26-O-universal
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
[ -f $R/$N/TRAIN_DONE ] || DATA=$M/mix-data-48m "$SCRIPTS_DIR/run_mix2.sh" $N O $GPUS 29821 48000000 --micro 1 || exit 1
[ -f /dev/shm/reserved_gpus ] && for g in ${GPUS//,/ }; do sed -i "s/\b$g\b//" /dev/shm/reserved_gpus; done
CK=$R/$N/checkpoint-48m.pt
{ for c in O42 O22 O43 O33 O44; do
    echo "MODEL=$M/model-2.6b DATA=$M/bench BENCHES='ruler4k ruler8k ruler16k' BATCH=24576 OURO_NO_CUDNN_SDP=1 \"$SCRIPTS_DIR/bench3.sh\" X26-${c}f $c $CK \$GPU 1"; done
  for c in O42 O43; do MA="path=$M/model-2.6b,condition=$c,checkpoint=$CK,max_length=16384"
    echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU o26x-$c-math - \"$MA\" \"--tasks minerva_math500\""
    echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU X26-$c-gsmfull - \"$MA\" \"--tasks gsm8k_cot --num_fewshot 3\""
    echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU X26-$c-mmlufull - \"$MA\" \"--tasks mmlu --num_fewshot 5\""; done; } | flock jobs.txt.lock tee -a jobs.txt > /dev/null
echo "$(date +%T) evals queued"
