#!/bin/bash
#SBATCH -J d30_thev
#SBATCH -p ALL --qos=normal
#SBATCH -c 8 --mem=48G -t 4:00:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec30_thev_%j.log
# Dec 30 (CVIU review dec30a): the cross-source test's analysis (scripts/dec30_thurcv_eval.py, reading fixed in its
# docstring), after the 12 runs of jobs/dec30/thurcv.sbatch. A 40-image smoke pass first, then the full run with checks.
# CPU only.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
# SUFFIX=v: the follow-up runs of jobs/dec30/thurcv_v.sbatch (epoch selected on held-out THUR15K images)
SFX=${SUFFIX:+_$SUFFIX}
$PY -I scripts/dec30_thur_cv.py scripts/dec30_thurcv_eval.py --workers $SLURM_CPUS_PER_TASK --b 200 --smoke 40 \
    ${SUFFIX:+--thur-fold-suffix $SUFFIX} --out results/dec30/thurcv${SFX}_smoke.json
echo "SMOKE_OK"
$PY -I scripts/dec30_thur_cv.py scripts/dec30_thurcv_eval.py --workers $SLURM_CPUS_PER_TASK \
    ${SUFFIX:+--thur-fold-suffix $SUFFIX} --out results/dec30/thurcv${SFX}.json
mkdir -p ~/sodsam/up/dec30
cp results/dec30/thurcv${SFX}.json ~/sodsam/up/dec30/
echo "THEV_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
