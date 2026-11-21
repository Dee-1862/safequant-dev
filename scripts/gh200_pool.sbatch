#!/bin/bash
#SBATCH --job-name=sq_gh200_pool
#SBATCH --account=YOUR_ALLOCATION
#SBATCH -N 1
#SBATCH --time=1:55:00
#SBATCH --output=scripts/logs/gh200/pool_%j.out
#SBATCH --error=scripts/logs/gh200/pool_%j.err
source "${SLURM_SUBMIT_DIR}/scripts/_env.sh"

# One GPU job of the gh200 rerun: runs tasks from scripts/gh200_rerun_tasks.sh in priority
# order, one task per GPU (CUDA_VISIBLE_DEVICES), until no task fits in the time left.
# Submitted by scripts/gh200_rerun_queue.sh (one job at a time on the interactive partition,
# e.g. --gpus-per-node=4 --cpus-per-task=64 --time=1:55:00).
# A task is started at most once: it is claimed with an atomic mkdir in $GH200_CLAIMS/<key>
# and is never started again automatically (status: running | done | failed rc=N | killed).
# A task whose output already exists is skipped. To rerun a crashed task, release it with
# `bash scripts/gh200_rerun_queue.sh --release <key> "<reason>"` (logged in RERUN_LOG.md).
set -uo pipefail   # not -e: one failed task must not stop the others
export SQ_GPTQ_DENSE=1                       # GPTQ cells load the dense dequantized copies
source scripts/gh200_rerun_tasks.sh
CLAIMS="${GH200_CLAIMS:-scripts/logs/gh200/claims}"
LOGS="scripts/logs/gh200"
mkdir -p "$CLAIMS" "$LOGS"
NGPU=$(nvidia-smi -L | wc -l)
THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / NGPU )); (( THREADS < 1 )) && THREADS=1
END=$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s 2>/dev/null || echo $(( $(date +%s) + 6600 )))
export SQ_LOAD_LOCK="${LOGS}/load_lock_${SLURM_JOB_ID}"   # one model load at a time (host memory)
echo "=== gh200 pool | job ${SLURM_JOB_ID} | ${NGPU} GPU(s), ${THREADS} threads each | ends $(date -d @"$END") ==="

declare -A PID_KEY=() SLOT_PID=()
mark_killed() {
  for k in "${PID_KEY[@]}"; do echo "killed (job ${SLURM_JOB_ID} ended)" > "$CLAIMS/$k/status"; done
  echo "[$(date +%T)] job ending: running tasks marked killed"; exit 1
}
trap mark_killed TERM INT

reap() {   # collect finished tasks, free their GPU slots
  local s pid rc
  for s in "${!SLOT_PID[@]}"; do
    pid=${SLOT_PID[$s]}
    if ! kill -0 "$pid" 2>/dev/null; then
      rc=0; wait "$pid" || rc=$?
      local k=${PID_KEY[$pid]}
      if (( rc == 0 )); then echo done > "$CLAIMS/$k/status"; else echo "failed rc=${rc}" > "$CLAIMS/$k/status"; fi
      echo "[$(date +%T)] finished ${k} rc=${rc}"
      unset "PID_KEY[$pid]" "SLOT_PID[$s]"
    fi
  done
}

while :; do
  reap
  started=0
  while IFS=$'\t' read -r key est out cmd; do
    (( ${#SLOT_PID[@]} >= NGPU )) && break
    [[ -e "$CLAIMS/$key" || -e "$out" ]] && continue
    left=$(( (END - $(date +%s)) / 60 ))
    (( est * 14 / 10 > left )) && continue          # would not finish in this job
    mkdir "$CLAIMS/$key" 2>/dev/null || continue    # another job claimed it first
    for s in $(seq 0 $((NGPU - 1))); do [[ -z "${SLOT_PID[$s]:-}" ]] && break; done
    log="${LOGS}/${key}_${SLURM_JOB_ID}.log"
    printf 'job %s node %s gpu %s start %s\n%s\n' "$SLURM_JOB_ID" "$(hostname -s)" "$s" "$(date '+%F %T')" "$cmd" \
      > "$CLAIMS/$key/info"
    echo running > "$CLAIMS/$key/status"
    ( export CUDA_VISIBLE_DEVICES=$s OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
             OPENBLAS_NUM_THREADS=$THREADS SQ_FIT_JOBS=$THREADS
      exec bash -c "$cmd" ) > "$log" 2>&1 &
    PID_KEY[$!]=$key; SLOT_PID[$s]=$!; started=1
    echo "[$(date +%T)] start ${key} on GPU ${s} (est ${est} min, ${left} min left) -> ${log}"
  done < <(gh200_tasks)
  if (( ${#SLOT_PID[@]} == 0 && started == 0 )); then
    echo "[$(date +%T)] nothing left that fits in this job"; break
  fi
  sleep 30
done
echo "=== gh200 pool done | $(date) ==="
