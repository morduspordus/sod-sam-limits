#!/bin/bash
#SBATCH -J sod_sfold
#SBATCH -p VISION -A vision_group -q vision -w watgpu208 --gres=gpu:visiongpu:1 --nice=100
#SBATCH -c 6 --mem=40G -t 2-00:00:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec9c_sfold_%A_%a.log
# Round-5 reviews, experiment 1: Samba retrained on one half of DUTS-TR (official recipe, ImageNet VMamba-S
# backbone, no selection on DUTS-TE), then its maps of the other half (out-of-fold) and of the benchmarks.
# Ada node only (the Samba kernels have no sm_120 build). SMOKE=1: one short epoch and a few predictions.
set -e
FOLDS=(A B); F=${FOLDS[$SLURM_ARRAY_TASK_ID]}
ENV=~/venvs/samba
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
nvidia-smi -L
if [ "$SMOKE" = 1 ]; then
  EXTRA="--epoch 1 --max-iters 60 --save-epochs 1"; CK=checkpoints/oof_smoke; EP=1
else
  EXTRA="--epoch 50 --save-epochs 30 40 50"; CK=checkpoints/oof; EP=50
fi
$ENV/bin/python -u train/train_rgb_fold.py --fold $F --save_fold $CK $EXTRA
OUT=~/samba/preds_oof$([ "$SMOKE" = 1 ] && echo _smoke)/fold$F
SETS="DUTS-TR-$F DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS MSOD MSRA-B1K"
[ "$SMOKE" = 1 ] && SETS="ECSSD"
DATASETS="$SETS" $ENV/bin/python -u test/test_rgb_sodsam.py --num_thread 4 --model_path $CK/samba_${F}_ep$EP.pth \
  --testsavefold $OUT > ~/samba/oof_pred_${F}_$SLURM_JOB_ID.log 2>&1 || { tail -30 ~/samba/oof_pred_${F}_$SLURM_JOB_ID.log; exit 4; }
for d in $SETS; do echo "$d $(ls $OUT/$d/Mamba | wc -l)"; done
echo SFOLD_DONE
