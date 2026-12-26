#!/bin/bash
#SBATCH -J d27_dinofull
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=64G -t 16:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_dinofull_%j.log
# Dec 27 (reviews dec26c r2 M1, r3 M4): the DUTS-TR head without SAM's masks with the FULL DINOv2 feature, all 1024
# channels of ViT-L/14 at 896 pixels (a 64 x 64 grid like SAM's embedding, no PCA; the head's 1x1 convolution learns the
# projection), in place of the 256-channel PCA of the 32 x 32 grid of samba_hz_oof_dinonm_s*. Otherwise exactly as
# jobs/dec26/nomask.sbatch (out-of-fold maps, 30 epochs, selection on MSOD + MSRA-B1K, whose maps are written too).
# The cache (8 MB per image, about 190 GB for DUTS-TR with flips and the validation sets) is built once on this node's
# local disk in a directory unique to this job, used by the three seeds in turn, and removed when the job ends (it is
# scratch this job creates; nothing else is touched). Test sets: the benchmarks, SOC-Val and the held-out sets (live).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export DINOV2_FULL_DIR=/tmp/oveksler_dinofull_${SLURM_JOB_ID}
case "$DINOV2_FULL_DIR" in /tmp/oveksler_dinofull_[0-9]*) ;; *) echo "bad cache dir $DINOV2_FULL_DIR"; exit 2 ;; esac
[ -e "$DINOV2_FULL_DIR" ] && { echo "exists $DINOV2_FULL_DIR"; exit 2; }
free=$(df --output=avail -BG /tmp | tail -1 | tr -dc 0-9)
echo "/tmp free ${free}G"; [ "$free" -ge 260 ] || { echo "not enough node-local disk"; exit 3; }
mkdir -p "$DINOV2_FULL_DIR"
trap 'rm -rf -- "$DINOV2_FULL_DIR"; echo "removed $DINOV2_FULL_DIR"' EXIT
# smoke: one embedding of the right shape before the long build
$PY -I -c "
import sys; sys.path[:0] = ['.', 'scripts']
import numpy as np, dinov2_embed as D
from sodsam import data
m = D.build(size=D.SIZE_FULL); i = data.list_ids('DUTS-TR')[0]
e = D.embedding_full(m, data.load_image('DUTS-TR', i)); assert e.shape == (1024, 64, 64) and np.isfinite(e).all(), e.shape
print('smoke ok', e.shape, float(np.abs(e).mean()))"
$PY -I scripts/dinov2_embed.py embed-full --datasets DUTS-TR --flip
$PY -I scripts/dinov2_embed.py embed-full --datasets MSOD MSRA-B1K
du -sh "$DINOV2_FULL_DIR"
for S in 0 1 2; do
  TAG=samba_hz_oof_dinofull_s$S
  $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 5 --train-dataset DUTS-TR \
      --seed $S --inputs rgb sod --sam-embed --embed-live --embed-source dinov2full --tag $TAG \
      --test-datasets $BENCH SOC-Val $HELD
  cp results/head/$TAG.json $UP/
  echo "DINOFULL_SEED_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
done
echo "DINOFULL_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
