#!/bin/bash
#SBATCH -J d27_vsttr
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu1109
#SBATCH -c 8 --mem=40G -t 20:00:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec27_vsttr_%A_%a.log
# Dec 27 (reviews dec27 r3 M2): VST++-T (official RGB_VST code and default recipe, scripts/vstt_train.py) on Samba's
# DUTS-TR half A (task 0), half B (task 1) and all of DUTS-TR (task 2), from scripts/vstt_prep.py's sets. The sodc venv
# (cu118 wheels, Ada nodes). Checkpoints ~/sodc/vstt/run_<set>/RGB_VST.pth.
set -e
SETS=(A B full); SET=${SETS[$SLURM_ARRAY_TASK_ID]}
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) set $SET start $(TZ=UTC date '+%m-%d %H:%M') UTC"
nvidia-smi -L
~/venvs/sodc/bin/python -I ~/sodsam/code_dec26/scripts/vstt_train.py --set $SET --out ~/sodc/vstt/run_$SET --seed 0 \
    --port $((29511 + SLURM_ARRAY_TASK_ID + 10 * (SLURM_ARRAY_JOB_ID % 100)))
ls -la ~/sodc/vstt/run_$SET
echo "VSTT_TRAIN_JOB_DONE $SET $(TZ=UTC date '+%m-%d %H:%M') UTC"
