#!/bin/bash
#SBATCH -J d27_p3eval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=32G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_p3eval_%j.log
# Dec 27 (reviews dec26c item 2): SAM's own mask with the box prompt plus uncertainty-driven points against the Samba
# map and against SAM's mask with the box prompt (scripts/dec27_p3_eval.py). CPU only. Smoke on 40 images first.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY -I scripts/dec27_p3_eval.py --measures results/dec26_measures/measures.json --workers 8 --limit 40 --out results/dec27_p3/smoke.json
$PY -I scripts/dec27_p3_eval.py --measures results/dec26_measures/measures.json --workers 8
mkdir -p ~/sodsam/up/dec27_p3 && cp results/dec27_p3/p3_eval.json ~/sodsam/up/dec27_p3/
echo "P3EVAL_JOB_DONE $(TZ=UTC date +%H:%M) UTC"
