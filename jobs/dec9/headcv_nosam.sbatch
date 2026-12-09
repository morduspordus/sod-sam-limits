#!/bin/bash
#SBATCH -J sod_hcvns
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 5:00:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec9b_hcvns_%A_%a.log
# Round-4 reviews: the cross-fitted fusion head (trained on one half of the five benchmarks, tested on the other,
# as head_cv.sbatch) without SAM's inputs (image and SOD map only).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
SODS=(samba samba selfreformer selfreformer); FOLDS=(A B A B)
SOD=${SODS[$SLURM_ARRAY_TASK_ID]}; FOLD=${FOLDS[$SLURM_ARRAY_TASK_ID]}
if [ "$FOLD" = A ]; then TR=A; TE=B; else TR=B; TE=A; fi
TRAIN=""; TEST=""
for d in $BENCH; do TRAIN="$TRAIN $d:$TR"; TEST="$TEST $d:$TE"; done
echo "SOD=$SOD FOLD=$FOLD train$TRAIN test$TEST"
gpu_check
$PY scripts/train_head.py --sod-model $SOD --prompt mask_zoom --epochs 30 --workers 5 --inputs rgb sod \
    --train-dataset $TRAIN --test-datasets $TEST --seed 0 --tag ${SOD}_hz_nosam_cv$FOLD
cp results/head/${SOD}_hz_nosam_cv$FOLD.json $UP/
echo HCVNS_DONE
