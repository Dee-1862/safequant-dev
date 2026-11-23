#!/bin/bash
# Queue for the single-environment rerun (tag gh200). Login-node runner (light: squeue/sbatch
# every 60 s, no compute): whenever the interactive partition ($SLURM_INTERACTIVE_PARTITION,
# one job per user) is free, it submits scripts/gh200_pool.sbatch, which works through
# scripts/gh200_rerun_tasks.sh in priority order on all GPUs of one node. Prints each job id
# and log path. Stops when every task is claimed and no pool job is left.
#
#   bash scripts/gh200_rerun_queue.sh --list                 # tasks, estimates, status
#   bash scripts/gh200_rerun_queue.sh --test-only            # sbatch --test-only (start estimate)
#   nohup setsid bash scripts/gh200_rerun_queue.sh >> scripts/logs/gh200/queue.log 2>&1 &
#   bash scripts/gh200_rerun_queue.sh --release <key> "<reason>"   # rerun one crashed task
# Env: GH200_TIERS (default "X 1 2 3 5 6 7 C 5b 4"), GH200_GPUS (4), GH200_TIME (1:55:00),
# GH200_SHORT_TIME (unset = off; e.g. 1:00:00): while a pending task fits a job of this length
# (1.4 x estimate), jobs are submitted with it (short jobs start sooner via backfill); long
# tasks get GH200_TIME jobs once only they are left.
# The body is one function, read in full before it runs, so editing this file cannot break a
# running copy.
main() {
  set -u
  cd "$(dirname "$0")/.."
  source scripts/load_env.sh
  source scripts/gh200_rerun_tasks.sh
  local PART="${SLURM_INTERACTIVE_PARTITION:?set SLURM_INTERACTIVE_PARTITION in .env}"
  local CLAIMS="${GH200_CLAIMS:-scripts/logs/gh200/claims}" LOGS="scripts/logs/gh200"
  local GPUS="${GH200_GPUS:-4}" TIME="${GH200_TIME:-1:55:00}"
  local SHORT="${GH200_SHORT_TIME:-}" SHORT_MIN=0
  [[ -n "$SHORT" ]] && SHORT_MIN=$(( $(date -u -d "1970-01-01 $SHORT" +%s) / 60 - 5 ))
  local ARGS=(--gpus-per-node="$GPUS" --cpus-per-task=$((16 * GPUS)) --mem=$((110 * GPUS))G)
  mkdir -p "$CLAIMS" "$LOGS"
  log() { echo "[$(date '+%F %T')] $*"; }

  case "${1:-}" in
    --list)
      local n=0 tot=0 key est out cmd st
      while IFS=$'\t' read -r key est out cmd; do
        st=$( [[ -e "$out" ]] && echo "output exists" || cat "$CLAIMS/$key/status" 2>/dev/null || echo pending)
        printf '%-28s %4s min  %s\n' "$key" "$est" "$st"; n=$((n + 1)); tot=$((tot + est))
      done < <(gh200_tasks)
      echo "${n} tasks, ${tot} GPU-min estimated (~$((tot / 60)) GPU-h; ${GPUS} GPUs per job)"
      return ;;
    --test-only)
      SQ_GPUS_PER_NODE="$GPUS" SLURM_PARTITION="$PART" bash scripts/submit.sh scripts/gh200_pool.sbatch --test-only "${ARGS[@]}" --time="$TIME"
      return ;;
    --release)
      local key="${2:?--release <key> <reason>}" why="${3:?give a reason}"
      [[ -d "$CLAIMS/$key" ]] || { echo "no claim for $key"; return 1; }
      grep -q "^running" "$CLAIMS/$key/status" 2>/dev/null && { echo "$key is still running"; return 1; }
      [[ -f RERUN_LOG.md ]] || printf '# Rerun log (gh200)\n\nTasks rerun after a crash. Each task ran to completion at most once.\n\n| Date | Task | First attempt | Reason |\n|---|---|---|---|\n' > RERUN_LOG.md
      printf '| %s | %s | %s | %s |\n' "$(date '+%F %T')" "$key" \
        "$(head -1 "$CLAIMS/$key/info" 2>/dev/null); $(cat "$CLAIMS/$key/status")" "$why" >> RERUN_LOG.md
      mv "$CLAIMS/$key" "$CLAIMS/.released_${key}_$(date +%s)"
      log "released $key (logged in RERUN_LOG.md)"; return ;;
  esac

  log "queue start: tiers ${GH200_TIERS:-X 1 2 3 5 6 7 C 5b 4}, ${GPUS} GPUs x ${TIME} (short ${SHORT:-off}) on ${PART}"
  local current=""
  while :; do
    local pending=0 short=0 key est out cmd
    while IFS=$'\t' read -r key est out cmd; do
      [[ -e "$CLAIMS/$key" || -e "$out" ]] && continue
      pending=$((pending + 1)); (( est * 14 / 10 <= SHORT_MIN )) && short=$((short + 1))
    done < <(gh200_tasks)
    local busy; busy=$(squeue -h -u "$USER" -p "$PART" -o %i 2>/dev/null)
    if [[ -n "$current" && -z "$(squeue -h -j "$current" -o %i 2>/dev/null)" ]]; then
      log "job $current ended: $(sacct -j "$current" -X -n -o State,Elapsed 2>/dev/null | xargs)"; current=""
    fi
    if (( pending == 0 )) && [[ -z "$busy" ]]; then log "every task claimed; queue done"; break; fi
    if (( pending > 0 )) && [[ -z "$busy" ]]; then
      local id t="$TIME"; (( short > 0 )) && t="$SHORT"
      id=$(SQ_GPUS_PER_NODE="$GPUS" SLURM_PARTITION="$PART" bash scripts/submit.sh scripts/gh200_pool.sbatch --parsable "${ARGS[@]}" --time="$t" 2>&1 | tail -1)
      id=${id%%;*}
      if [[ "$id" =~ ^[0-9]+$ ]]; then
        current=$id; log "submitted job ${id} (${pending} tasks pending, time ${t}) -> ${LOGS}/pool_${id}.out"
      else
        log "submit failed: ${id}"
      fi
    fi
    sleep 60
  done
}
main "$@"; exit
