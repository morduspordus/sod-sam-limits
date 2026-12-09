#!/bin/bash
#SBATCH -J sod_hemb
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=24G -t 4:00:00
#SBATCH --array=0-5%2
#SBATCH -o /u801/oveksler/sodsam/dec9_hemb_%A_%a.log
# Dec 9 reviews (TVC, IJCV): the paper's fusion head plus SAM's frozen image embedding, 3 seeds per SOD model.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
SODS=(samba samba samba selfreformer selfreformer selfreformer); SEEDS=(0 1 2 0 1 2)
SOD=${SODS[$SLURM_ARRAY_TASK_ID]}; SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
TAG=${SOD}_hz_emb_s$SEED
echo "SOD=$SOD SEED=$SEED TAG=$TAG"
gpu_check
$PY scripts/train_head.py --sod-model $SOD --prompt mask_zoom --epochs 30 --workers 5 --train-dataset MSRA-B4K \
    --val-datasets MSOD MSRA-B1K --test-datasets $BENCH --seed $SEED --sam-embed --tag $TAG
cp results/head/$TAG.json $UP/
echo HEMB_DONE
