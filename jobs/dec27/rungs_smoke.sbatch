#!/bin/bash
#SBATCH -J d27_rsmoke
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=48G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_rsmoke_%j.log
# Dec 27 evening: smoke of scripts/dec26_rungs.py after the reviews dec27c changes (fsplit, ci90, family 1 vs vote and
# vs the Samba map, dec4kh groups), 30 images per set, no checks
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec26_rungs.py --workers 8 --smoke 30 --out results/dec26_rungs/smoke_dec27c.json
echo SMOKE_OK
