#!/bin/bash
#SBATCH -J sod_oofvt
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=64G -t 12:00:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec9c_oofvt_%A_%a.log
# Experiment 1b: the paper's vote (graph cut: linear unary + the paper's pairwise terms, binary output) tuned on the
# out-of-fold Samba maps of DUTS-TR with SAM 2.1's zoom-in prompt, with the paper's search (300 random settings,
# 2 rounds of 80 refinements, seed 0). Task 0: full energy. Task 1: unary only (--pairwise none). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
PW=(paper none); P=${PW[$SLURM_ARRAY_TASK_ID]}
export CUDA_VISIBLE_DEVICES=-1
n=$(ls $SODSAM_OUT/samba_oof/DUTS-TR/sod | wc -l); echo "DUTS-TR maps $n"; [ $n -ge 10500 ] || exit 3
$PY scripts/tune2.py --sod-model samba_oof --prompt mask_zoom --datasets DUTS-TR --unary linear --pairwise $P \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 8 --mem-budget 48
J=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_${P}_binary_all.json
[ -s $J ] || exit 4
mkdir -p $UP/oof && cp $J $UP/oof/
echo OOFVT_DONE
