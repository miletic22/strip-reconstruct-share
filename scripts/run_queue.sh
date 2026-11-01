#!/bin/sh
# Run heavy jobs one at a time, stopping a job if the Mac runs low on memory.
#
#   sh scripts/run_queue.sh <jobs.txt> [min_free_percent]
#
# jobs.txt: one shell command per line (# comments allowed). Each job runs in its own process
# group; every 5 s the system-wide free memory percentage (memory_pressure -Q) is checked, and
# below min_free_percent (default 20) the whole job group is killed and the queue stops. Several
# parallel pile runs hung and rebooted this machine on 2026-10-31; this is the guard against it.
# Log: <jobs.txt>.log
JOBS=$1
MIN=${2:-20}
LOG="$JOBS.log"
set -m
while IFS= read -r cmd; do
  case "$cmd" in ''|'#'*) continue ;; esac
  echo "$(date '+%H:%M:%S') START $cmd" >> "$LOG"
  sh -c "$cmd" >> "$LOG" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    free=$(memory_pressure -Q 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
    if [ -n "$free" ] && [ "$free" -lt "$MIN" ]; then
      echo "$(date '+%H:%M:%S') MEMORY LOW ($free% free): killing job and stopping the queue" >> "$LOG"
      kill -TERM -"$pid" 2>/dev/null; sleep 5; kill -KILL -"$pid" 2>/dev/null
      exit 1
    fi
    sleep 5
  done
  wait "$pid"; rc=$?
  echo "$(date '+%H:%M:%S') END rc=$rc" >> "$LOG"
done < "$JOBS"
echo "$(date '+%H:%M:%S') QUEUE DONE" >> "$LOG"
