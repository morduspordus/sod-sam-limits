#!/bin/bash
#SBATCH -J sod_samft
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 5:00:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec9b_samft_%A_%a.log
# Round-4 reviews: SAM 2.1's mask decoder fine-tuned as the refiner (finetune_sam_decoder.py), one per SOD model,
# then the paired bootstrap of the fine-tuned SAM's map against the SOD map on the benchmarks and SOC.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
SODS=(samba selfreformer); SOD=${SODS[$SLURM_ARRAY_TASK_ID]}; TAG=${SOD}_samft
echo "SOD=$SOD TAG=$TAG"
gpu_check
$PY scripts/finetune_sam_decoder.py --sod-model $SOD --epochs 8 --tag $TAG
$PY scripts/bootstrap_ci.py --maps sod=$SOD:sod samft=$TAG:sod --compare samft-sod --datasets $BENCH SOC-Val --tag samft_$SOD --workers 4
cp results/samft/$TAG.json results/bootstrap/samft_$SOD.json $UP/
echo SAMFT_JOB_DONE
