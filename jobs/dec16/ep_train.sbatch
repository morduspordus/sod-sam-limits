#!/bin/bash
#SBATCH -J sod_ep16tr
#SBATCH -p VISION -A vision_group --qos=vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec16_eptrain_%j.log
# Dec 16 (reviewer M6, strength vs architecture): early checkpoints of the fold-A Samba model. The fold-A run of
# ~/sodsam/samba_fold.sbatch saved only epochs 30/40/50. This reruns the same command (train_rgb_fold.py --fold A,
# same seed 1024, official recipe) for 8 epochs (under 2 h) and keeps epochs 2, 3, 5 and 8. The cosine schedule has T_max = 10
# epochs whatever --epoch is, so epochs 1-8 follow the same recipe as the 50-epoch run (11.7 min per epoch there).
# Ada node only (the Samba kernels have no sm_120 build).
set -e
ENV=~/venvs/samba
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
nvidia-smi -L
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$ENV/bin/python -u train/train_rgb_fold.py --fold A --save_fold checkpoints/oof_early --epoch 8 --save-epochs 2 3 5 8
ls -la checkpoints/oof_early
echo "EPTRAIN_DONE $(TZ=UTC date +%H:%M) UTC"
