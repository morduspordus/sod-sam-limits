#!/bin/bash
#SBATCH -J sod_hqtune
#SBATCH -p ALL -A vision_group --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 48 --mem=96G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec12_hqtune_%j.log
# IJCV Q7, stage 2 (CPU): the paper's vote (linear unary, paper pairwise, binary) tuned on DIS-VD-1k with the HQ-SAM 2
# masks, with the search of the paper's IS-Net vote (archive hr_cut.sbatch: 300 random, 2 rounds of 80, seed 0).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
n=$(ls $SODSAM_OUT/isnet/DIS-VD-1k/sam_mask_zoom_hq 2>/dev/null | wc -l); echo "hq files $n"; [ "$n" = 1411 ] || exit 3
echo "job $SLURM_JOB_ID host $(hostname) $(date +%H:%M)"
$PY scripts/tune2.py --sod-model isnet --datasets DIS-VD-1k --prompt mask_zoom_hq --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --shrink 0.3 --seed 0 --workers 48 | grep -i "held-out\|best"
res=results/tune2/isnet_DIS-VD-1k_mask_zoom_hq_linear_paper_binary_all.json
[ -s $res ] || { echo "MISSING $res"; exit 4; }
mkdir -p ~/sodsam/up/dec12; cp $res ~/sodsam/up/dec12/
echo "HQTUNE_DONE $(date +%H:%M)"
