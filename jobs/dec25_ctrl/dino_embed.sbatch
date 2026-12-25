#!/bin/bash
#SBATCH -J dino_emb
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_dino_emb_%j.log
# Dec 25 (reviews dec25b r1, r3, r4, r5): the DINOv2 ViT-L/14 embedding cache for the head control with a strong frozen
# feature that is not SAM's (scripts/dinov2_embed.py): PCA on 600 DUTS-TR images, then DUTS-TR with flips and the
# validation sets MSOD + MSRA-B1K (~11 GB float16). Test sets are embedded live by the heads.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 30 ] || { echo "only ${avail} GB free, need 30"; exit 5; }
[ -s ~/sodsam/weights_nonsam/dinov2_vitl14/model.safetensors ] || { echo "missing DINOv2 weights"; exit 3; }
$PY -I scripts/dinov2_embed.py fit-pca --n 600
$PY -I scripts/dinov2_embed.py embed --datasets DUTS-TR --flip
$PY -I scripts/dinov2_embed.py embed --datasets MSOD MSRA-B1K
$PY -I - <<'PY'
import sys; sys.path[:0] = [".", "scripts"]
import numpy as np, dinov2_embed as d
from sodsam import data
i = data.list_ids("DUTS-TR")[0]
a = np.load(d.OUT / "DUTS-TR" / f"{i}.npy"); b = np.load(d.OUT / "DUTS-TR" / f"{i}_f.npy")
print("shape", a.shape, a.dtype, "mean abs", float(np.abs(a).mean()), "flip differs", float(np.abs(a.astype(np.float32) - b).mean()))
assert a.shape == (256, 32, 32) and a.dtype == np.float16 and np.isfinite(a).all()
print("DINO_CACHE_OK")
PY
du -sh $SODSAM_OUT/dinov2_embed
echo "DINO_EMB_DONE $(TZ=UTC date +%H:%M) UTC"
