# sourced by the dec12 GPU jobs, which are submitted twice (VISION and ALL twins, as hr_pmean.sbatch):
#   sbatch -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" <job>
#   sbatch -p ALL -A vision_group --qos=normal --gres=gpu:1 --constraint=ADA6000 <job>
# The first twin to start (per array task) takes the lock and cancels the other's same task; a twin that finds the
# lock owned by another job exits 1. A preempted and requeued twin keeps its job id and so its lock.
twin_lock() {
  local key=${SLURM_JOB_NAME}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}
  local me=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
  local L=~/sodsam/output/.twin_$key
  if mkdir $L 2>/dev/null; then echo $me > $L/id
  else
    sleep 2; local owner=$(cat $L/id 2>/dev/null)
    [ "$owner" = "$me" ] || { echo "twin $owner owns $L, exiting"; exit 1; }
  fi
  for j in $(squeue -u oveksler -h -n $SLURM_JOB_NAME -o %A | sort -u | grep -vx "$me"); do
    echo "cancel twin ${j}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
    scancel ${j}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}
  done
  echo "job $SLURM_JOB_ID ($me${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}) partition $SLURM_JOB_PARTITION host $(hostname) $(date +%H:%M)"
}
