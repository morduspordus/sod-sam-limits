#!/bin/bash
#SBATCH -J sod_uhrsd
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=48G -t 2:00:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec9c_uhrsd_%A_%a.log
# Experiment 2: SAM 2.1 on 1024-px crops along the BiRefNet boundary on UHRSD-TE, split into two halves (ids
# T, T+2, ...) so that each job stays under 2 h (shared big-job cap). Same settings as hr_native.sbatch task 1.
set -e
T=$SLURM_ARRAY_TASK_ID
export SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SAM2_ROOT=~/sodsam/sam2_repo
cd ~/sodsam/code_dec9
nvidia-smi -L
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
$PY scripts/run_sam_stitch.py --sod-model birefnet --datasets UHRSD-TE --lams 8 --sigmas 10 --shard $T 2
echo UHRSD_DONE
