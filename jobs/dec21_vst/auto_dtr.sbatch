#!/bin/bash
#SBATCH -J sod_autodtr
#SBATCH --nice=160
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 3:59:00
#SBATCH -o /u801/oveksler/sodsam/dec22_autodtr_%A_%a.log
# Dec 22 (draft7 review, major 4): SAM's loose automatic masks on fold A's predicted half of DUTS-TR, 3 shards
# (scripts/dec22_auto_ids.py), for the object-like corruption of the out-of-fold maps.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
$PY -I scripts/dec22_auto_ids.py --shard $SLURM_ARRAY_TASK_ID --n-shards 3 || exit 4
echo "AUTODTR_DONE $(TZ=UTC date +%H:%M) UTC"
