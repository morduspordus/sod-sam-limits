# sourced by the dec24_headctl jobs (review dec24b, major 2): code_dec18, the sam2 venv, uploads to up/dec24_headctl
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
PY=~/venvs/sam2/bin/python
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
UP=~/sodsam/up/dec24_headctl
mkdir -p $UP
echo "job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} host $(hostname) start $(TZ=UTC date '+%m-%d %H:%M') UTC"
nvidia-smi -L 2>/dev/null || true
