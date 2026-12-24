#!/bin/bash
#SBATCH -J sod_hopair
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec24_hopair_%j.log
# Dec 24 (review dec24c, M2): paired held-out intervals (scripts/dec24_heldout_paired.py). CPU only.
source ~/sodsam/code_dec23/jobs/dec23_heldout/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$RUN scripts/dec24_heldout_paired.py --workers 30
mkdir -p ~/sodsam/up/dec24_heldout_paired && cp results/dec24_heldout_paired/heldout_paired.json ~/sodsam/up/dec24_heldout_paired/
echo "HOPAIR_DONE $(TZ=UTC date +%H:%M) UTC"
