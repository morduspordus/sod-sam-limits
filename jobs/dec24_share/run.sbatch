#!/bin/bash
#SBATCH -J share_ci
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_share_%j.log
# Dec 24 (reviews dec24f): intervals for Table headroom's shares and Samba's null-vote shares, and PASCAL-S without its
# empty ground truths (scripts/dec24_share_ci.py). CPU only.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I scripts/dec24_share_ci.py --workers 30
mkdir -p ~/sodsam/up/dec24_share && cp results/dec24_share_ci/share_ci.json ~/sodsam/up/dec24_share/
echo "SHARE_DONE $(TZ=UTC date +%H:%M) UTC"
