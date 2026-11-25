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
# Light tasks (estimate <= GH200_LIGHT_MIN, default 20 min: geometry, controls) may share a GPU,
# up to GH200_SLOTS per GPU (default 3); they must fit 2.5 x estimate in the time left.
# Heavier tasks only start on an empty GPU and run alone; while one that fits is waiting for
# a GPU to empty, no lower-priority light task is started (priority order is kept).
# Submitted by scripts/gh200_rerun_queue.sh (one job at a time on the interactive partition,
# e.g. --gpus-per-node=4 --cpus-per-task=64 --time=1:55:00).
# A task is started at most once: it is claimed with an atomic mkdir in $GH200_CLAIMS/<key>
# and is never started again automatically (status: running | done | failed rc=N | killed).
# A task whose output already exists is skipped. To rerun a crashed task, release it with
# `bash scripts/gh200_rerun_queue.sh --release <key> "<reason>"` (logged in RERUN_LOG.md).
# Resumable tasks (LR-QAT, keys lrqat_*) are the exception: they save their state and exit with
# code 75 shortly before the job ends (the end time is passed as SQ_END_EPOCH); the claim is then
# removed so the next job continues the run. A resumable task killed at the job end is released too.
set -uo pipefail   # not -e: one failed task must not stop the others
export SQ_GPTQ_DENSE=1                       # GPTQ cells load the dense dequantized copies
source scripts/gh200_rerun_tasks.sh
CLAIMS="${GH200_CLAIMS:-scripts/logs/gh200/claims}"
LOGS="scripts/logs/gh200"
mkdir -p "$CLAIMS" "$LOGS"
NGPU=$(nvidia-smi -L | wc -l)
SLOTS="${GH200_SLOTS:-3}" LIGHT="${GH200_LIGHT_MIN:-20}"
FULL=$(( ${SLURM_CPUS_PER_TASK:-16} / NGPU )); (( FULL < 1 )) && FULL=1     # threads for a task alone on its GPU
THREADS=$(( FULL / SLOTS )); (( THREADS < 1 )) && THREADS=1                 # threads for a light task
END=$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s 2>/dev/null || echo $(( $(date +%s) + 6600 )))
export SQ_LOAD_LOCK="${LOGS}/load_lock_${SLURM_JOB_ID}"   # one model load at a time (host memory)
echo "=== gh200 pool | job ${SLURM_JOB_ID} | ${NGPU} GPU(s), up to ${SLOTS} light tasks per GPU, ${FULL} threads alone / ${THREADS} shared | ends $(date -d @"$END") ==="

declare -A PID_KEY=() PID_GPU=() GPU_N=() GPU_HEAVY=()
for g in $(seq 0 $((NGPU - 1))); do GPU_N[$g]=0; GPU_HEAVY[$g]=0; done
mark_killed() {
  for k in "${PID_KEY[@]}"; do
    if [[ $k == lrqat_* ]]; then rm -rf "$CLAIMS/$k"     # resumes from its last saved state
    else echo "killed (job ${SLURM_JOB_ID} ended)" > "$CLAIMS/$k/status"; fi
  done
  echo "[$(date +%T)] job ending: running tasks marked killed"; exit 1
}
trap mark_killed TERM INT

reap() {   # collect finished tasks, free their GPU slots
  local pid rc g
  for pid in "${!PID_KEY[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rc=0; wait "$pid" || rc=$?
      local k=${PID_KEY[$pid]}
      if (( rc == 75 )); then rm -rf "$CLAIMS/$k"        # paused with saved state: next job continues
      elif (( rc == 0 )); then echo done > "$CLAIMS/$k/status"; else echo "failed rc=${rc}" > "$CLAIMS/$k/status"; fi
      echo "[$(date +%T)] finished ${k} rc=${rc}$( (( rc == 75 )) && echo ' (paused, state saved)')"
      g=${PID_GPU[$pid]}; GPU_N[$g]=$(( GPU_N[$g] - 1 )); GPU_HEAVY[$g]=0
      unset "PID_KEY[$pid]" "PID_GPU[$pid]"
    fi
  done
}

while :; do
  reap
  started=0 drain=0
  while IFS=$'\t' read -r key est out cmd; do
    [[ -e "$CLAIMS/$key" || -e "$out" ]] && continue
    left=$(( (END - $(date +%s)) / 60 ))
    light=0; (( est <= LIGHT && SLOTS > 1 )) && light=1
    (( light && drain )) && continue                # a higher-priority heavy task is waiting
    s=""                                            # GPU for this task
    for g in $(seq 0 $((NGPU - 1))); do
      if (( light )); then (( GPU_HEAVY[$g] == 0 && GPU_N[$g] < SLOTS )) && { s=$g; break; }
      else (( GPU_N[$g] == 0 )) && { s=$g; break; }; fi
    done
    if [[ -z "$s" ]]; then                          # no GPU free for this kind of task
      (( ! light && est * 14 / 10 <= left )) && drain=1
      continue
    fi
    if (( light && GPU_N[$s] > 0 )); then
      (( est * 25 / 10 > left )) && continue        # shared GPU runs slower
    else
      (( est * 14 / 10 > left )) && continue        # would not finish in this job
    fi
    mkdir "$CLAIMS/$key" 2>/dev/null || continue    # another job claimed it first
    log="${LOGS}/${key}_${SLURM_JOB_ID}.log"
    printf 'job %s node %s gpu %s start %s\n%s\n' "$SLURM_JOB_ID" "$(hostname -s)" "$s" "$(date '+%F %T')" "$cmd" \
      > "$CLAIMS/$key/info"
    echo running > "$CLAIMS/$key/status"
    th=$THREADS; (( light )) || th=$FULL
    ( export CUDA_VISIBLE_DEVICES=$s OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th \
             OPENBLAS_NUM_THREADS=$th SQ_FIT_JOBS=$th SQ_END_EPOCH=$END
      exec bash -c "$cmd" ) > "$log" 2>&1 &
    PID_KEY[$!]=$key; PID_GPU[$!]=$s; started=1
    GPU_N[$s]=$(( GPU_N[$s] + 1 )); (( light )) || GPU_HEAVY[$s]=1
    echo "[$(date +%T)] start ${key} on GPU ${s} (${GPU_N[$s]} on it; est ${est} min, ${left} min left) -> ${log}"
  done < <(gh200_tasks)
  if (( ${#PID_KEY[@]} == 0 && started == 0 )); then
    echo "[$(date +%T)] nothing left that fits in this job"; break
  fi
  sleep 30
done
echo "=== gh200 pool done | $(date) ==="
