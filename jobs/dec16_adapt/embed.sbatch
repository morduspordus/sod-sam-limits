#!/bin/bash
#SBATCH -J sod_a16emb
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_embed_%j.log
# Dec 16 review: cache SAM 2.1's image embedding for the head + SAM features trained on DUTS-TR (with the flipped
# images, as for MSRA-B4K in dec9/embed.sbatch) and its validation sets MSOD + MSRA-B1K (~45 GB; deleted by
# cleanup.sbatch after the heads). Test sets are embedded live (--embed-live). Then a smoke run of the head
# (48 images, 1 epoch, test ECSSD).
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 70 ] || { echo "only ${avail} GB free, need 70"; exit 5; }
gpu_check
$PY scripts/sam_embed.py --datasets DUTS-TR --flip
$PY scripts/sam_embed.py --datasets MSOD MSRA-B1K
du -sh $SODSAM_OUT/sam_embed/*
$PY scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 1 --workers 5 --train-dataset DUTS-TR \
    --max-train 48 --sam-embed --embed-live --tag samba_hz_oof_emb_smoke --test-datasets ECSSD
cp results/head/samba_hz_oof_emb_smoke.json $UP2/
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo EMBED_DONE
