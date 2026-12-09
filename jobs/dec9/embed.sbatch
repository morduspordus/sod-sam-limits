#!/bin/bash
#SBATCH -J sod_embed
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=24G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9_embed_%j.log
# Dec 9 reviews (TVC, IJCV): cache SAM 2.1 image embeddings (~55 GB, delete after the heads are trained).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 120 ] || { echo "only ${avail} GB free, need 120"; exit 5; }
gpu_check
$PY scripts/sam_embed.py --datasets MSRA-B4K --flip
$PY scripts/sam_embed.py --datasets MSOD MSRA-B1K $BENCH
du -sh $SODSAM_OUT/sam_embed
echo EMBED_DONE
