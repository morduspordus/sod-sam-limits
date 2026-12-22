#!/bin/bash
#SBATCH -J sod_embc
#SBATCH --nice=100
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec21_embc_res_%j.log
# Dec 21c review (major 2): recompute SAM 2.1's image-embedding cache for the head with SAM's embedding, exactly as
# code_dec9 jobs/dec16_adapt/embed.sbatch (DUTS-TR with the flipped images, MSOD, MSRA-B1K; ~45 GB), which its
# cleanup job deleted. Same sam_embed.py (identical in code_dec9 and code_dec18). Nothing is deleted here.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 70 ] || { echo "only ${avail} GB free, need 70"; exit 5; }
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
# resumes the cache that the cancelled watgpu1008 twin (1836333) began: sam_embed.py skips existing files
$PY -I scripts/sam_embed.py --datasets DUTS-TR --flip
$PY -I scripts/sam_embed.py --datasets MSOD MSRA-B1K
$PY -I scripts/dec21_embed_verify.py --datasets DUTS-TR --flip || exit 5
$PY -I scripts/dec21_embed_verify.py --datasets MSOD MSRA-B1K || exit 5
for d in DUTS-TR MSOD MSRA-B1K; do
  t=$($PY -I -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$d')))")
  n=$(ls $SODSAM_OUT/sam_embed/$d | grep -v "_f.npy$" | grep -c ".npy$" || true)
  echo "$d embeddings $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
n=$(ls $SODSAM_OUT/sam_embed/DUTS-TR | grep -c "_f.npy$" || true); echo "DUTS-TR flipped $n"
du -sh $SODSAM_OUT/sam_embed/*
df -h ~ | tail -1
echo "EMBC_DONE $(TZ=UTC date +%H:%M) UTC"
