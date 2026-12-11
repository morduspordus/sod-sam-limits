#!/bin/bash
#SBATCH -J sod_b1tune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec11_b1tune_%A_%a.log
# Dec 11 reviews (IJCV W1): the paper's vote retuned for F with beta^2 = 1 (SODSAM_BETA2=1 switches the F curve of
# sodsam.metrics), on all tuning images (MSOD + MSRA-B1K + MSRA-B4K) with the paper's search (300 random settings,
# 2 rounds of 80, seed 0). Output ..._all_beta1.json (the paper's file is never touched). CPU only.
#   task 0: samba, task 1: selfreformer
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1 SODSAM_BETA2=1
SODS=(samba selfreformer); SOD=${SODS[$SLURM_ARRAY_TASK_ID]}
$PY scripts/tune2.py --sod-model $SOD --prompt mask_zoom --datasets MSOD MSRA-B1K MSRA-B4K --unary linear \
    --pairwise paper --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 32
J=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_beta1.json
[ -s $J ] || exit 4
mkdir -p ~/sodsam/up/dec11 && cp $J ~/sodsam/up/dec11/
echo B1TUNE_DONE
