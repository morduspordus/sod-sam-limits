# sourced by the dec16_adapt jobs: the dec9 environment (ADA6000 only: the sam2 venv), uploads to up/dec16_adapt
source ~/sodsam/code_dec9/jobs/dec9/common.sh
UP2=~/sodsam/up/dec16_adapt
mkdir -p $UP2
echo "job $SLURM_JOB_ID ${SLURM_ARRAY_TASK_ID:+task $SLURM_ARRAY_TASK_ID }host $(hostname) start $(TZ=UTC date '+%m-%d %H:%M') UTC"
