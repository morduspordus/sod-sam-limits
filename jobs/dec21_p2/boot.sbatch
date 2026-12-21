#!/bin/bash
#SBATCH -J sod_p2m_boot
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 4 --mem=24G -t 0:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_p2boot_%j.log
# Dec 21: earlier vs recent SOD models with the box prompt, paired bootstrap over images (scripts/dec21_p2_share_boot.py,
# as dec18_share_boot.py). Needs the seven models_<sod>.json and their cached curves. CPU only.
source ~/sodsam/code_dec18/jobs/dec21_p2/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
for m in "${ALL7[@]}"; do [ -s results/dec21_p2/models_$m.json ] || { echo "missing models_$m.json"; exit 3; }; done
$PY -I scripts/dec21_p2_share_boot.py
cp results/dec21_p2/share_boot_p2.json $UP/
echo "P2MBOOT_DONE $(TZ=UTC date +%H:%M) UTC"
