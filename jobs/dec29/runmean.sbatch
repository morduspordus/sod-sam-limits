#!/bin/bash
#SBATCH -J d29_runmean
#SBATCH -p ALL --qos=normal -c 8 --mem=64G -t 10:00:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec29_runmean_%j.log
# Dec 29 check (not for the paper's numbers): scripts/dec26_rungs.py --runmean, every rung's interval as the interval of
# its run mean (runs resampled with replacement and averaged) instead of a single drawn run; compared with
# rungs_dec27c.json by scripts/dec29_runmean_diff.py to list the claims whose significance would change.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
$RUN scripts/dec26_rungs.py --runmean --workers 8 --out results/dec26_rungs/rungs_runmean.json
mkdir -p ~/sodsam/up/dec29
cp results/dec26_rungs/rungs_runmean.json ~/sodsam/up/dec29/
echo "RUNMEAN_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
