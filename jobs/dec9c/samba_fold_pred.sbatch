#!/bin/bash
#SBATCH -J sod_sfpred
#SBATCH -p VISION -A vision_group -q vision -w watgpu208 --gres=gpu:visiongpu:1 --nice=100
#SBATCH -c 4 --mem=32G -t 4:00:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec9c_sfpred_%A_%a.log
# Experiment 1, prediction only: the maps of the fold models from their saved epoch-50 checkpoints. The fold job
# (samba_fold.sbatch, 1791376) trained and saved all checkpoints, but its training process exited with code 1 after
# FOLD_TRAIN_DONE, so set -e stopped it before this step. Same commands as the second half of samba_fold.sbatch.
set -e
FOLDS=(A B); F=${FOLDS[$SLURM_ARRAY_TASK_ID]}
ENV=~/venvs/samba
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
nvidia-smi -L
CK=checkpoints/oof; EP=50
[ -s $CK/samba_${F}_ep$EP.pth ] || { echo "missing $CK/samba_${F}_ep$EP.pth"; exit 3; }
OUT=~/samba/preds_oof/fold$F
SETS="DUTS-TR-$F DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS MSOD MSRA-B1K"
DATASETS="$SETS" $ENV/bin/python -u test/test_rgb_sodsam.py --num_thread 4 --model_path $CK/samba_${F}_ep$EP.pth \
  --testsavefold $OUT > ~/samba/oof_pred_${F}_$SLURM_JOB_ID.log 2>&1 || { tail -30 ~/samba/oof_pred_${F}_$SLURM_JOB_ID.log; exit 4; }
for d in $SETS; do echo "$d $(ls $OUT/$d/Mamba | wc -l)"; done
echo SFOLD_DONE
