#!/bin/bash
#SBATCH -J sod_p2head
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008
#SBATCH -c 6 --mem=32G -t 1:59:00
#SBATCH --array=0-5%2
#SBATCH -o /u801/oveksler/sodsam/dec20_p2head_%A_%a.log
# Dec 20: the paper's fusion head (train_head.py, the arguments of results/heads/<sod>_hz.json) with SAM's masks and
# probabilities of P2 instead of the paper's prompt: trained on MSRA-B4K, epoch chosen on MSOD + MSRA-B1K, tested on
# the five benchmarks. task 0-2 samba seeds 0-2, task 3-5 selfreformer seeds 0-2. Tags <sod>_hzp2_s<seed>.
source ~/sodsam/code_dec18/jobs/dec20_p2/common.sh
T=$SLURM_ARRAY_TASK_ID
SODS=(samba samba samba selfreformer selfreformer selfreformer); SOD=${SODS[$T]}; SEED=$((T % 3))
TAG=${SOD}_hzp2_s$SEED
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD seed $SEED tag $TAG"
gpu_check
[ -s results/dec20_p2/maskcheck_${SOD}_MSRA-B4K.json ] || { echo "SAM run of $SOD not checked"; exit 3; }
$PY -I scripts/train_head.py --sod-model $SOD --prompt $P2 --train-dataset MSRA-B4K --val-datasets MSOD MSRA-B1K \
    --test-datasets DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS --epochs 30 --batch 16 --size 352 --lr 1e-3 \
    --workers 5 --seed $SEED --tag $TAG
cp results/head/$TAG.json $UP/
echo "P2HEAD_DONE $(TZ=UTC date +%H:%M) UTC"
