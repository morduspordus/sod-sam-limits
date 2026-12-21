#!/bin/bash
#SBATCH -J sod_b1null
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 5:59:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec20_b1null_%A_%a.log
# Dec 20 CVIU reviews (vote at beta^2 = 1 without controls): the null votes of Table 3 / S8 retuned for beta^2 = 1
# (SODSAM_BETA2=1), with exactly the search of the paper's null votes and of its beta^2 = 1 vote (all 5167 tuning images,
# 300 + 2 x 80 candidates, seed 0, no initial candidates). Samba only. CPU only.
#   task 0 null_ens2 (SelfReformer, VSCode-S, VST++-B), 1 null_perm (SAM's masks of another image), 2 null_tta (flip, sizes)
source ~/sodsam/code_dec18/jobs/dec20_q/common.sh
export CUDA_VISIBLE_DEVICES=-1 SODSAM_BETA2=1
T=$SLURM_ARRAY_TASK_ID
PS=(null_ens2 null_perm null_tta); P=${PS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC prompt $P beta2 $SODSAM_BETA2"
$PY -I scripts/tune2.py --sod-model samba --prompt $P --unary linear --pairwise paper --output binary \
    --datasets $TUNE --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 46
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_${P}_linear_paper_binary_all_beta1.json
[ -s $J ] || { echo "missing $J"; exit 4; }
cp $J $UP/
echo "B1NULL_DONE $(TZ=UTC date +%H:%M) UTC"
