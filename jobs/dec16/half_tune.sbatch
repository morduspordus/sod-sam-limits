#!/bin/bash
#SBATCH -J sod_h16tune
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec16_halftune_%j.log
# Dec 16: the paper's vote tuned for samba_halfA exactly as for Samba
# (results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json): linear unary, paper pairwise,
# binary output, all 5167 tuning images, 300 random settings + 2 rounds of 80, seed 0. CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY scripts/tune2.py --sod-model samba_halfA --prompt mask_zoom --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 32
J=results/tune2/samba_halfA_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
[ -s "$J" ] || exit 4
mkdir -p ~/sodsam/up/dec16 && cp "$J" ~/sodsam/up/dec16/
echo "HALFTUNE16_DONE $(TZ=UTC date +%H:%M) UTC"
