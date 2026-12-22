#!/bin/bash
#SBATCH -J sod_b1m
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 3:59:00
#SBATCH --array=0-4
#SBATCH -o /u801/oveksler/sodsam/dec22_b1m_%A_%a.log
# Dec 22 (CVIU review concern 3): the vote retuned for beta^2 = 1 for the five other SOD models of Fig. 2, exactly as
# Samba's and SelfReformer's (code_dec9 jobs/dec11/beta1_tune.sbatch: SODSAM_BETA2=1, all 5167 tuning images, 300 + 2 x 80,
# seed 0), then evaluated at beta^2 = 1 on the benchmarks (scripts/dec22_beta1_models.py). CPU only.
#   tasks 0-4: mdsam vscode vstpp u2net u2netp
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
export SODSAM_BETA2=1
MS=(mdsam vscode vstpp u2net u2netp); M2=${MS[$SLURM_ARRAY_TASK_ID]}
J=results/tune2/${M2}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_beta1.json
[ -e $J ] && { echo "exists $J"; exit 4; }
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID model $M2 beta2 $SODSAM_BETA2"
$PY -I scripts/tune2.py --sod-model $M2 --prompt mask_zoom --datasets MSOD MSRA-B1K MSRA-B4K --unary linear \
    --pairwise paper --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 46
[ -s $J ] || { echo "missing $J"; exit 4; }
$PY -I scripts/dec22_beta1_models.py --sod-model $M2 --tune-json $J --workers 46
mkdir -p $UP/beta1 && cp $J results/dec22_beta1/$M2.json $UP/beta1/ && cp results/dec22_beta1/curves/curves_${M2}_*.npz $UP/beta1/
echo "B1M_DONE $(TZ=UTC date +%H:%M) UTC"
