#!/bin/bash
#SBATCH -J sod_p2check
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=24G -t 0:45:00
#SBATCH -o /u801/oveksler/sodsam/dec22_p2check_%j.log
# Dec 22: the untuned decoder of finetune_sam_decoder.py reproduces SAM's own single-mask output for both prompts
# (scripts/dec22_samft_prompt_check.py); samft_p2.sbatch requires this log's "prompt check ok".
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L
$PY -I scripts/dec22_samft_prompt_check.py --dataset ECSSD --n 40
$PY -I scripts/dec22_samft_prompt_check.py --dataset DUT-OMRON --n 40
