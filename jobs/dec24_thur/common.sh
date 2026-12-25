# sourced by the dec24_thur jobs (review dec24e M3): THUR15K as a third held-out benchmark, ordinary resolution, run
# exactly as the dec23_heldout pipeline (code_dec23, whose heads/adapters/votes are links into code_dec9/code_dec18);
# the colour-region heads run in code_dec18 (where they were trained). New output folders only: output/<model>/THUR15K,
# output/*_colreg_*_ho. RUN registers THUR15K (scripts/dec24_thur_run.py).
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
CODE=${CODE:-code_dec23}
cd ~/sodsam/$CODE
PY=~/venvs/sam2/bin/python
DS=THUR15K
RUN="$PY scripts/dec24_thur_run.py"
UP=~/sodsam/up/dec24_thur
mkdir -p $UP
echo "job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} host $(hostname) $(TZ=UTC date +%H:%M) UTC code $CODE"
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
n_ids() { $PY -c "import sys; sys.path[:0] = ['.', 'scripts']; import dec24_thur_run as t; t.register(); from sodsam import data; print(len(data.list_ids('$1')))"; }
[ -s scripts/dec24_thur_run.py ] || { echo "missing scripts/dec24_thur_run.py (NFS lag?)"; exit 4; }
