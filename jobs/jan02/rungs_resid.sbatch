#!/bin/bash
#SBATCH -J j02_rungs
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109,watgpu1209
#SBATCH -c 8 --mem=96G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/jan02_rungs_%j.log
# Jan 2 (review dec30b r01 M1, M5): scripts/dec26_rungs.py with the residual groups vres, lres, nres (own generators),
# then scripts/jan02_resid_report.py (every rungs_dec27c.json value unchanged, then the residual pairs). Groups whose
# maps are not all there yet are left out; SUFFIX names the output.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec26_rungs.py --workers 8 --out results/dec26_rungs/rungs${SUFFIX}.json
$PY -I scripts/jan02_resid_report.py results/dec26_rungs/rungs${SUFFIX}.json
mkdir -p ~/sodsam/up/jan01; cp results/dec26_rungs/rungs${SUFFIX}.json ~/sodsam/up/jan01/
echo "RUNGS_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
