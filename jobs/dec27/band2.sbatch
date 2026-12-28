#!/bin/bash
#SBATCH -J d27_band2
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=48G -t 4:00:00
#SBATCH -a 0
#SBATCH -o /u801/oveksler/sodsam/dec27_band2_%A_%a.log
# Dec 28: scripts/dec27e_band2.py (robustness of the outline band: both models, both prompts, held-out sets, on top of the vote)
# task 1, SAM's box-prompt outline in a tuned band around Samba's contour (M6, scripts/dec27e_band.py). Smoke first.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
if [ $SLURM_ARRAY_TASK_ID = 0 ]; then SC=dec27e_band2; else SC=dec27e_band2; fi
$RUN scripts/$SC.py --workers 8 --smoke 30 --out results/dec27e/${SC}_smoke.json
$RUN scripts/$SC.py --workers 8 --out results/dec27e/$SC.json
cp results/dec27e/$SC.json $UP/
echo "REVE_DONE $SC $(TZ=UTC date '+%m-%d %H:%M') UTC"
