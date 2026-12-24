#!/bin/bash
#SBATCH -J sod_hcev
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_hcev_%j.log
# Dec 24 (review dec24b, major 2): the head controls against the 2x2 (scripts/dec24_head_controls.py). CPU only.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
PY=~/venvs/sam2/bin/python
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY -I scripts/dec24_head_controls.py --limit 40 --b 50 --workers 30 --datasets ECSSD
$PY -I scripts/dec24_head_controls.py --workers 30
mkdir -p ~/sodsam/up/dec24_2x2 && cp results/dec24_head_2x2/head_controls.json ~/sodsam/up/dec24_2x2/
echo "HCEV_DONE $(TZ=UTC date +%H:%M) UTC"
