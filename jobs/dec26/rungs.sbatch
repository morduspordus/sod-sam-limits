#!/bin/bash
#SBATCH -J d26_rungs
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=96G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/dec26_rungs_%j.log
# Dec 26 (reviews dec26 items 1-3): scripts/dec26_rungs.py, the second protocol's rungs with both prompts and the matched
# non-SAM learners, F^max and validation thresholds, nested; secondary Holm family for the box prompt on the held-out
# sets. Groups whose maps are not all there yet are left out (the script lists them). Smoke on 30 images first.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec26_rungs.py --workers 8 --smoke 30 --out results/dec26_rungs/smoke.json
$RUN scripts/dec26_rungs.py --workers 8 --out results/dec26_rungs/rungs${SUFFIX}.json
cp results/dec26_rungs/rungs${SUFFIX}.json $UP/
echo "RUNGS_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
