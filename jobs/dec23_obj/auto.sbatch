#!/bin/bash
#SBATCH -J sod_obj_auto
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 1:29:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec23_objauto_%A_%a.log
# Dec 23: SAM's loose automatic masks on MSRA-B4K (the other seven datasets have them), shard i of 2.
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
gpu_check
$PY -I scripts/dec23_auto_shard.py --dataset MSRA-B4K --shard $SLURM_ARRAY_TASK_ID --n-shards 2
echo "OBJAUTO_DONE $(TZ=UTC date +%H:%M) UTC"
