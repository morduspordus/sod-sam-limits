#!/bin/bash
#SBATCH -J thur_holm
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_thur_holm_%j.log
# Dec 24 (review dec24e M3): the confirmatory family, every rung against the vote on the three held-out benchmarks,
# Holm-corrected (scripts/dec24_heldout_holm.py, code_dec23; HRSOD-TE-1k and UHRSD-TE-1k checked against heldout.json). CPU.
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers 30
cp results/dec24_heldout_holm/heldout_holm.json $UP/
echo "THUR_HOLM_DONE $(TZ=UTC date +%H:%M) UTC"
