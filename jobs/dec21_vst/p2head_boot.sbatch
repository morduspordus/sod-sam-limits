#!/bin/bash
#SBATCH -J sod_p2hboot
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 16 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_p2hboot_%j.log
# Dec 21 (CVIU review, major 1): the box-prompt fusion head (jobs/dec20_p2/head.sbatch, 3 seeds per SOD model) per
# benchmark with its nested interval over images and seeds, exactly as the paper's head (scripts/dec16_head_seed_boot.py
# --p2). The maps are in ~/sodsam/out_p2. Every run's F^max must reproduce results/dec20_p2/heads/<sod>_hzp2_s<k>.json,
# and the SOD map results/eval_<sod>_final.json (1e-6). CPU only.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/out_p2
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
grep -q "RUNS_P2" scripts/dec16_head_seed_boot.py || { echo "old code"; exit 4; }
~/venvs/sam2/bin/python -I scripts/dec16_head_seed_boot.py --p2 --models selfreformer samba --workers 15
mkdir -p ~/sodsam/up/dec21_vst/head_seed && cp results/dec21_p2/head_seed/*.json results/dec21_p2/head_seed/table.tex ~/sodsam/up/dec21_vst/head_seed/
echo "P2HBOOT_DONE $(TZ=UTC date +%H:%M) UTC"
