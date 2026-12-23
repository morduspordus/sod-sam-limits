#!/bin/bash
#SBATCH -J sod_cpsp
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=48G -t 5:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_cpsp_%A_%a.log
# Dec 23 (review l, major 6): CascadePSP's network retrained on DUTS-TR with Samba's out-of-fold maps
# (scripts/dec23_cpsp_train.py), then applied to Samba's maps of the five benchmarks and the two held-out sets.
#   task 0-2  ImageNet initialization, seeds 0-2, 30000 iterations   (tags cpsp_oof_s0..2)
#   task 3    the published CascadePSP weights fine-tuned, seed 0, 10000 iterations   (tag cpsp_ft_oof_s0)
#   SMOKE=1   20 iterations and 5 test images per set, tags *_smoke (both initializations, task 0 and 3)
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
cd ~/sodsam/code_dec18
PY=~/venvs/sam2/bin/python
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
nvidia-smi -L
T=$SLURM_ARRAY_TASK_ID
SETS="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS HRSOD-TE-1k UHRSD-TE-1k"
if [ "$T" -le 2 ]; then INIT=imagenet; SEED=$T; IT=30000; TAG=cpsp_oof_s$T
else INIT=cascadepsp; SEED=0; IT=10000; TAG=cpsp_ft_oof_s0; fi
X=""
# SOFT=1 (Dec 23): the soft map as the coarse input, ImageNet initialization only (tasks 0-2), tags cpsp_soft_oof_s*
if [ "$SOFT" = 1 ]; then [ "$T" -le 2 ] || { echo "SOFT=1 is for tasks 0-2"; exit 2; }; TAG=cpsp_soft_oof_s$T; X="--soft-input"; fi
[ "$SMOKE" = 1 ] && { X="$X --smoke"; TAG=${TAG}_smoke; }
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $SODSAM_OUT/$TAG (not overwritten)"; exit 3; }
$PY -I scripts/dec23_cpsp_train.py --init $INIT --seed $SEED --iters $IT --tag $TAG --workers 6 --test-datasets $SETS $X
echo "CPSPJOB_DONE $(TZ=UTC date +%H:%M) UTC"
