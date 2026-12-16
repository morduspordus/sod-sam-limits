#!/bin/bash
#SBATCH -J sod_f17chk
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 16 --mem=32G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec17_floatcheck_%j.log
# Dec 17: reproduction of the paper's 8-bit Samba maps by rounding the rerun's float maps (and by the rerun's PNGs), and
# the saturation of the 8-bit and float maps and of Samba's raw logits (scripts/dec17_float_check.py). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY -I scripts/dec17_float_check.py --root $SODSAM_OUT/samba_float --workers 16 --out results/dec17_float/check.json
mkdir -p ~/sodsam/up/dec17_float && cp results/dec17_float/check.json ~/sodsam/up/dec17_float/
echo "FLOATCHECK16_DONE $(TZ=UTC date +%H:%M) UTC"
