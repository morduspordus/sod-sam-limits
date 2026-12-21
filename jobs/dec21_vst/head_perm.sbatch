#!/bin/bash
#SBATCH -J sod_hperm
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 3:59:00
#SBATCH --array=0-4%3
#SBATCH -o /u801/oveksler/sodsam/dec21_hperm_%A_%a.log
# Dec 21 (CVIU review, major 2): the null of Table 4 for the two stronger frozen-SAM heads of Table 5. Each head is
# retrained exactly as before but with SAM's masks and probabilities of ANOTHER image (prompt null_perm) in place of its
# own, so it keeps the statistics of SAM's inputs but no information about the image.
#   tasks 0-2  out-of-fold DUTS-TR head (as code_dec9 jobs/dec9c oof_train.sbatch, seeds 0-2), tag samba_hz_oof_perm_s<seed>
#   tasks 3-4  cross-fitted head, fold A / B (as jobs/dec9/headcv_nosam.sbatch with SAM's inputs), tag samba_hz_perm_cv<F>
# SOC-Val is left out (no null_perm masks there). GPU on watgpu208 (ADA6000).
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
gpu_check
T=$SLURM_ARRAY_TASK_ID
if [ $T -le 2 ]; then
  TAG=samba_hz_oof_perm_s$T
  [ -s $SODSAM_OUT/samba_oof/DUTS-TR/sam_null_perm/scores.json ] || { echo "no DUTS-TR null_perm"; exit 4; }
  [ -e $SODSAM_OUT/$TAG ] && { echo "exists $TAG"; exit 4; }
  echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG"
  $PY -I scripts/train_head.py --sod-model samba_oof --prompt null_perm --epochs 30 --workers 5 --train-dataset DUTS-TR \
      --seed $T --tag $TAG --test-datasets $BENCH
  $PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod o=samba_hz_oof_s$T:sod --compare x-sod o-x \
      --datasets $BENCH --tag $TAG --workers 5
else
  F=$([ $T = 3 ] && echo A || echo B); if [ $F = A ]; then TR=A; TE=B; else TR=B; TE=A; fi
  TAG=samba_hz_perm_cv$F
  [ -e $SODSAM_OUT/$TAG ] && { echo "exists $TAG"; exit 4; }
  TRAIN=""; TEST=""
  for d in $BENCH; do TRAIN="$TRAIN $d:$TR"; TEST="$TEST $d:$TE"; done
  echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG train$TRAIN test$TEST"
  $PY -I scripts/train_head.py --sod-model samba --prompt null_perm --epochs 30 --workers 5 \
      --train-dataset $TRAIN --test-datasets $TEST --seed 0 --tag $TAG
fi
mkdir -p $UP/heads && cp results/head/$TAG.json $UP/heads/
[ -s results/bootstrap/$TAG.json ] && cp results/bootstrap/$TAG.json $UP/heads/${TAG}_boot.json
echo "HPERM_DONE $(TZ=UTC date +%H:%M) UTC"
