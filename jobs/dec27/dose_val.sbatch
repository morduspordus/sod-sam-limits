#!/bin/bash
#SBATCH -J d27_dose
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=32G -t 6:00:00
#SBATCH --array=0-13%7
#SBATCH -o /u801/oveksler/sodsam/dec27_doseval_%A_%a.log
# Dec 27 (reviews dec26b item 4): the dose-response at validation thresholds (scripts/dec27_dose_val.py). CPU only.
# Code ~/sodsam/code_dec18 (where the dose levels were tuned and evaluated). New folder only: results/dec27_dose_val.
set -e
TAGS=(samba_obj samba_col samba_obj_f050 samba_obj_f150 samba_obj_f200 samba_obj_f250 samba_col_f050 samba_col_f150 samba_col_f200 samba_col_f250 samba_mor_f050 samba_mor_f100 samba_mor_f150 samba_mor_f200)
export SOD=${TAGS[$SLURM_ARRAY_TASK_ID]}
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
J=$(tune_json $SOD)
[ -s "$J" ] || { echo "missing $J"; exit 3; }
$PY -I scripts/dec27_dose_val.py --sod-model $SOD --tune-json "$J" --workers 8
mkdir -p ~/sodsam/up/dec27_dose_val && cp results/dec27_dose_val/$SOD.json ~/sodsam/up/dec27_dose_val/
echo "D27DOSE_DONE $SOD $(TZ=UTC date +%H:%M) UTC"
