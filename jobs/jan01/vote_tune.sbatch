#!/bin/bash
#SBATCH -J j01_votetune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109,watgpu1209
#SBATCH -c 8 --mem=48G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/jan01_votetune_%j.log
# Jan 1 (CVIU review dec30b r01 M1): the paper's vote saved as gc_zoom on the tuning sets MSOD, MSRA-B1K and MSRA-B4K
# (as jobs/dec26/votep1ho.sbatch did on the held-out sets), the input of the vote-residual head (train_head.py
# --vote-residual), which trains on MSRA-B4K and selects on MSOD + MSRA-B1K.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_zoom \
    --method "v2:$HOME/sodsam/code_dec9/results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json" \
    --datasets $VAL MSRA-B4K --workers 8
for d in $VAL MSRA-B4K; do echo "samba $d $(ls $SODSAM_OUT/samba/$d/gc_zoom | wc -l) of $(n_ids $d)"; done
echo "VOTETUNE_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
