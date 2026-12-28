#!/bin/bash
#SBATCH -J d28_band3
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=48G -t 4:00:00
#SBATCH -a 0
#SBATCH -o /u801/oveksler/sodsam/dec28_band3_%A_%a.log
# Dec 28: scripts/dec28_band3.py (review dec28a M2, M3: non-SAM controls for the outline band, where the vote acts)
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
if [ $SLURM_ARRAY_TASK_ID = 0 ]; then SC=dec28_band3; else SC=dec28_band3; fi
mkdir -p results/dec28
$RUN scripts/$SC.py --workers 8 --smoke 30 --out results/dec28/${SC}_smoke.json
$RUN scripts/$SC.py --workers 8 --out results/dec28/$SC.json
cp results/dec28/$SC.json $UP/
echo "REVE_DONE $SC $(TZ=UTC date '+%m-%d %H:%M') UTC"
