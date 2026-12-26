#!/bin/bash
#SBATCH -J d27_tta
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=32G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_ttaval_%j.log
# Dec 27 (reviews dec26b item 4): the test-time mean at validation thresholds (scripts/dec27_tta_val.py). CPU only.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY -I scripts/dec27_tta_val.py --ref ~/sodsam/up/dec27/tta_eval_samba.json --workers 8 --out ~/sodsam/up/dec27/tta.json
