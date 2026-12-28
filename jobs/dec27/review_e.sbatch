#!/bin/bash
#SBATCH -J d27_reve
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=48G -t 4:00:00
#SBATCH -a 0-1
#SBATCH -o /u801/oveksler/sodsam/dec27_reve_%A_%a.log
# Dec 27 (review dec27e): task 0, the SAM-free ensemble of Samba's half-DUTS-TR models (M5, scripts/dec27e_ensemble.py);
# task 1, SAM's box-prompt outline in a tuned band around Samba's contour (M6, scripts/dec27e_band.py). Smoke first.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
if [ $SLURM_ARRAY_TASK_ID = 0 ]; then SC=dec27e_ensemble; else SC=dec27e_band; fi
$RUN scripts/$SC.py --workers 8 --smoke 30 --out results/dec27e/${SC}_smoke.json
$RUN scripts/$SC.py --workers 8 --out results/dec27e/$SC.json
cp results/dec27e/$SC.json $UP/
echo "REVE_DONE $SC $(TZ=UTC date '+%m-%d %H:%M') UTC"
