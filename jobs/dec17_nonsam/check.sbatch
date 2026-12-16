#!/bin/bash
#SBATCH -J sod_n17chk
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 4 --mem=16G -t 0:45:00
#SBATCH -o /u801/oveksler/sodsam/dec17n_check_%j.log
# Dec 17 review: SAM 2.1's Hiera-L trunk initialized from the ImageNet Hiera-L (timm hiera_large_224.mae_in1k_ft_in1k):
# every trunk tensor loaded with its shape, stages 1-2 equal to timm's Hiera with the exact position embedding,
# similarity with the split embedding, trainable parameter counts (scripts/nonsam_hiera_check.py). CPU only.
source ~/sodsam/code_dec9/jobs/dec17_nonsam/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "sha256 $(sha256sum $HIERA_W)"
$PY scripts/nonsam_hiera_check.py --weights $HIERA_W --images 16 --out results/nonsam/hiera_check.json
cp results/nonsam/hiera_check.json $UP3/
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo CHECK_DONE
