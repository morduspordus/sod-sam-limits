#!/bin/bash
#SBATCH -J sod_hcemb
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec24_hcemb_%A_%a.log
# Dec 24 (review dec24b, major 2): SAM 2.1's image-embedding cache for the heads with SAM's embedding, as
# dec16_adapt/embed.sbatch (deleted after those runs). Task 0 DUTS-TR with the flipped images, task 1 MSRA-B4K with
# the flipped images and the validation sets MSOD + MSRA-B1K. Test sets are embedded live by the heads.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 90 ] || { echo "only ${avail} GB free, need 90"; exit 5; }
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then $PY -I scripts/sam_embed.py --datasets DUTS-TR --flip
else $PY -I scripts/sam_embed.py --datasets MSRA-B4K --flip; $PY -I scripts/sam_embed.py --datasets MSOD MSRA-B1K; fi
du -sh $SODSAM_OUT/sam_embed/*
echo "HCEMB_DONE $(TZ=UTC date +%H:%M) UTC"
