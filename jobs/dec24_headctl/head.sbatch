#!/bin/bash
#SBATCH -J sod_hctl
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_hctl_%A_%a.log
# Dec 24 (review dec24b, major 2): the decoder's two DUTS-TR controls run for the fusion head, without and with SAM's
# image embedding, three seeds each, otherwise exactly as the out-of-fold heads (dec9c/oof_train.sbatch,
# dec16_adapt/head.sbatch: mask_zoom prompt, 30 epochs, selection on MSOD + MSRA-B1K).
#   task 0-2   DUTS-TR out-of-fold maps, the decoder's fixed 3950-image subset (subset seed 0)   samba_hz_oof_sub3950_s*
#   task 3-5   MSRA-B4K with the maps of the two half-DUTS-TR Samba models (samba_half)        samba_hz_half_s*
#   EMB=1      the same with SAM's image embedding (cache from embed.sbatch)  samba_hz_oof_emb_sub3950_s*, samba_hz_half_emb_s*
#   SMOKE=1    48 images, 1 epoch, test ECSSD, *_smoke
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
T=$SLURM_ARRAY_TASK_ID; S=$((T % 3))
if [ "$T" -le 2 ]; then BASE="--sod-model samba_oof --train-dataset DUTS-TR --subset 3950"; NAME=oof; SUF=_sub3950
else BASE="--sod-model samba_half --train-dataset MSRA-B4K"; NAME=half; SUF=""; fi
X=""; E=""
[ "$EMB" = 1 ] && { X="--sam-embed --embed-live"; E=_emb; }
TAG=samba_hz_${NAME}${E}${SUF}_s$S
EP=30; TESTS=$BENCH
[ "$SMOKE" = 1 ] && { TAG=${TAG}_smoke; EP=1; TESTS=ECSSD; X="$X --max-train 48"; }
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $SODSAM_OUT/$TAG (not overwritten)"; exit 3; }
echo "T=$T TAG=$TAG BASE=$BASE X=$X"
$PY -I scripts/train_head.py $BASE --prompt mask_zoom --epochs $EP --workers 5 --val-datasets MSOD MSRA-B1K \
    --seed $S --tag $TAG --test-datasets $TESTS $X
cp results/head/$TAG.json $UP/
echo "HCTL_DONE $(TZ=UTC date +%H:%M) UTC"
