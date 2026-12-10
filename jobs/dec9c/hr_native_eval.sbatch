#!/bin/bash
#SBATCH -J sod_hrnev
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=64G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_hrnev_%j.log
# Experiment 2, scoring: scripts/hr_native_outline.py at full resolution (CPU, 8 workers).
set -e
export SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output
cd ~/sodsam/code_dec9
~/venvs/sam2/bin/python scripts/hr_native_outline.py --models birefnet isnet --workers 8
mkdir -p ~/sodsam/up/dec9c && cp results/dec9c/hr_native_outline.json ~/sodsam/up/dec9c/
echo HRNEV_DONE
