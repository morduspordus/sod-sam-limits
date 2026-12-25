#!/bin/bash
#SBATCH -J colreg_head
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -a 0-2
#SBATCH -o /u801/oveksler/sodsam/dec24_colreg_head_%A_%a.log
# Dec 24 (review dec24e M1): the DUTS-TR out-of-fold head (dec9c oof heads: mask_zoom, 30 epochs, selection on MSOD +
# MSRA-B1K, all of DUTS-TR) with SAM's masks and probabilities replaced by the colour-region stand-ins (prompt colreg),
# three seeds. Output samba_hz_oof_colreg_s<seed>.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
S=$SLURM_ARRAY_TASK_ID
TAG=samba_hz_oof_colreg_s$S
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $SODSAM_OUT/$TAG (not overwritten)"; exit 3; }
$PY -I scripts/train_head.py --sod-model samba_oof --train-dataset DUTS-TR --prompt colreg --epochs 30 --workers 5 \
    --val-datasets MSOD MSRA-B1K --seed $S --tag $TAG --test-datasets $BENCH
cp results/head/$TAG.json $UP/
echo "COLREG_HEAD_DONE $(TZ=UTC date +%H:%M) UTC"
