#!/bin/bash
#SBATCH -J holm_ftune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_holm_ftune_%j.log
# Dec 25: the held-out Holm family with each soft map's threshold chosen on MSOD + MSRA-B1K (maps of jobs/dec25_tune/maps.sbatch). CPU.
set -e
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers 30 --measure ftune
cp results/dec24_heldout_holm/heldout_holm_ftune.json $UP/
echo "HOLM_FTUNE_DONE $(TZ=UTC date +%H:%M) UTC"
