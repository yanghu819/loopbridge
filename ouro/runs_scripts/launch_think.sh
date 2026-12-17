#!/bin/bash
# Ouro-2.6B-Thinking single-bank universal loop adapter (arm S, 48M KL tokens on the chat-template mix, teacher = native
# 4/4 Thinking). Reserves GPUS (dispatcher skips them), waits until they are idle, trains, then frees them and queues
# the reasoning evals (zero-shot chat template: MATH-500, GSM8K) for S4d / Sdd, d = 1..3.
# Run queued evals in $R/jobs.txt with: "$SCRIPTS_DIR/grid_worker.sh" <GPU> "$R/jobs.txt"
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPUS=$1; M="${M:-/dev/shm/big-small-ouro}"; R=$M/runs; mkdir -p "$R" && cd "$R"; N=T26-S-universal
[ -f "$M/mix-think-48m/manifest.json" ] && [ -d "$M/model-2.6b-think" ] || { echo "ERROR: missing $M/mix-think-48m or $M/model-2.6b-think" >&2; exit 1; }
echo "$GPUS" | tr , " " > /dev/shm/reserved_gpus
for g in ${GPUS//,/ }; do
  until [ "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; do sleep 60; done
done
echo "$(date +%T) $N on $GPUS"
[ -f $R/$N/TRAIN_DONE ] || MODEL=$M/model-2.6b-think DATA=$M/mix-think-48m "$SCRIPTS_DIR/run_mix2.sh" $N S $GPUS 29781 48000000 --micro 1 || { rm -f /dev/shm/reserved_gpus; exit 1; }
rm -f /dev/shm/reserved_gpus
CK=$R/$N/checkpoint-48m.pt
for c in S41 S11 S42 S22 S43 S33; do
  MA="path=$M/model-2.6b-think,condition=$c,checkpoint=$CK,max_length=16384,batch_tokens=262144,max_batch=64"
  echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU $N-$c-math500 - \"$MA\" \"--tasks math500_think --apply_chat_template\""
  echo "\"$SCRIPTS_DIR/lm1.sh\" \$GPU $N-$c-gsm - \"$MA\" \"--tasks gsm8k_think --apply_chat_template\""
done | flock jobs.txt.lock tee -a jobs.txt > /dev/null
echo "$(date +%T) evals queued"
