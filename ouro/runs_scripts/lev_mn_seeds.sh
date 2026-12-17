#!/bin/bash
# Lev decision models, fewer prefill than decision loops (m < n): seeds 1-3 for every prefill count of lev_mn.sh, so
# the m < n direction has the same four-seed replication as the main comparison (controls ctl-*-s{1,2,3} exist).
# Queues one line per run (train, then read LevBench development rows) and starts one grid_worker.sh per GPU; a worker
# only takes a job when its GPU is completely free (Lev training needs a dedicated high-VRAM GPU).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEV_SCRIPTS="${LEV_SCRIPTS:-${REPO_ROOT}/ouro/lev}"
LEV_WORK="${LEV_WORK:-/dev/shm/levwork}"
M="${M:-/dev/shm/big-small-ouro}"
Q="$M/runs/lev_seeds_q.txt"; mkdir -p "$M/runs" && cd "$M/runs"
R14=574fa66cb8bf5abdc979642d01cf2b79b16bfab1; R26=1ed04250da1a9936042725d302e81c8fa2ab5abd; R3=4a38e817c14b9f2c4b69b1e05cbda90395872f6b
mkdir -p "$LEV_WORK/train" "$LEV_WORK/rows"
job() {  # model base revision name m seed
  echo "$LEV_SCRIPTS/train_rd.sh $1 $2 $3 \$GPU 0 $LEV_WORK/train/$4 $5 $6 > $LEV_WORK/train-$4.log 2>&1 && $LEV_SCRIPTS/after_train.sh $4 \$GPU $5"
}
{
  for s in 1 2 3; do
    for m in 1 2 3; do
      job Lev-1.4B ByteDance/Ouro-1.4B $R14 rd$m-1.4B-s$s $m $s
      job Lev-2.6B ByteDance/Ouro-2.6B $R26 rd$m-2.6B-s$s $m $s
    done
    job Lev-3B Nanbeige/Nanbeige4.2-3B-Base $R3 rd1-3B-s$s 1 $s
  done
} | flock $Q.lock sh -c "cat >> $Q"
for g in 0 1 2 3 4 5 6 7; do setsid nohup "$SCRIPTS_DIR/grid_worker.sh" $g $Q 1 > /dev/null 2>&1 < /dev/null & done
