# Dec 25 (user): VISION/ALL twins. Every job of a twin pair has the same job name and array index; the first to start
# takes the lock ~/sodsam/twins/<TWIN_TAG>_<name>_<task> (mkdir is atomic), records its id, and cancels the other
# PENDING twin of the same name and task; a twin that finds the lock owned by another id exits 1 (dependents use
# afterany and check their inputs themselves). A requeued owner (ALL preemption) keeps its lock.
twin_lock() {
  local task="${SLURM_ARRAY_TASK_ID:-0}"
  local me="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${task}"
  local d=~/sodsam/twins/${TWIN_TAG:-dec25}_${SLURM_JOB_NAME}_${task}
  mkdir -p ~/sodsam/twins
  if mkdir "$d" 2>/dev/null; then
    echo "$me" > "$d/id"; echo "twin $me owns $d"
  else
    local owner; sleep 2; owner=$(cat "$d/id" 2>/dev/null || true)
    if [ "$owner" != "$me" ]; then echo "twin job $owner owns $d, exiting"; exit 1; fi
    echo "twin $me owns $d (requeued)"
  fi
  local j
  for j in $(squeue -r -u "$USER" -h -t PD -n "$SLURM_JOB_NAME" -o "%i"); do
    if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
      [ "${j##*_}" = "$task" ] || continue
      [ "$j" = "${SLURM_ARRAY_JOB_ID}_${task}" ] && continue
    else
      [ "$j" = "$SLURM_JOB_ID" ] && continue
    fi
    scancel "$j" && echo "cancelled pending twin $j"
  done
}
