#!/bin/bash
#SBATCH -J colreg_eval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_colreg_eval_%j.log
# Dec 24 (review dec24e M1): the SAM-free DUTS-TR head against the SAM heads, nested intervals (scripts/dec24_colreg_eval.py).
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I scripts/dec24_colreg_eval.py --workers 30 --runs ${RUNS:-3}
mkdir -p ~/sodsam/up/dec24_colreg && cp results/dec24_colreg/colreg_eval_r${RUNS:-3}.json ~/sodsam/up/dec24_colreg/
echo "COLREG_EVAL_DONE $(TZ=UTC date +%H:%M) UTC"
