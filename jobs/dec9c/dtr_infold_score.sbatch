#!/bin/bash
#SBATCH -J sod_dtrin
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_dtrin_%j.log
# Experiment 1 check: Fmax of the released (in-fold) Samba maps of DUTS-TR, next to the out-of-fold maps (.967).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY scripts/fuse_eval.py --sod-model samba --prompt mask_zoom --methods sod --datasets DUTS-TR --tag samba_dtr_infold --workers 8
cp results/eval_samba_dtr_infold.json $UP/oof/
echo DTRIN_DONE
