#!/bin/bash
#SBATCH -J sod_retune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH --array=1-20%10
#SBATCH -o /u801/oveksler/sodsam/dec15_retune_%A_%a.log
# Dec 15 (CVIU reviews): tuning variance of the vote for Samba. The paper's search (300 random settings, 2 rounds of
# 80), from scratch (no --init), on a with-replacement resample of the 5167 tuning images (seed 1000 + k) with search
# seed k, k = 1..20. CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
K=$SLURM_ARRAY_TASK_ID
$PY scripts/tune2.py --sod-model samba --prompt mask_zoom --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed $K --resample $K --workers 32
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_seed${K}_rs${K}.json
[ -s "$J" ] || exit 4
mkdir -p ~/sodsam/up/dec15 && cp "$J" ~/sodsam/up/dec15/
echo RETUNE_DONE
