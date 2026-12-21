#!/bin/bash
#SBATCH -J sod_vstrt
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 3:59:00
#SBATCH --array=1-20
#SBATCH -o /u801/oveksler/sodsam/dec21_vstrt_%A_%a.log
# Dec 21 (CVIU review, major 4): the tuning variance of the vote for VST++-B, exactly as Samba's (jobs/dec15/retune.sbatch):
# the paper's search (300 random settings, 2 rounds of 80), from scratch, on a with-replacement resample of the 5167
# tuning images (tune2.py --resample k) with search seed k, k = 1..20. CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
K=$SLURM_ARRAY_TASK_ID
J=results/tune2/${M}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_seed${K}_rs${K}.json
[ -e $J ] && { echo "exists $J"; exit 4; }
$PY -I scripts/tune2.py --sod-model $M --prompt mask_zoom --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed $K --resample $K --workers 46
[ -s "$J" ] || { echo "missing $J"; exit 4; }
cp "$J" $UP/
echo "VSTRT_DONE $(TZ=UTC date +%H:%M) UTC"
