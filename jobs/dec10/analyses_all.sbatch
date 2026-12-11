#!/bin/bash
#SBATCH -J sod_d10an
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=96G -t 3:00:00
#SBATCH --array=0-5
#SBATCH -o /u801/oveksler/sodsam/dec10_an_%A_%a.log
# Dec 10 reviews, CPU-only analyses on ALL (user: CPU jobs on ALL):
#   tasks 0-4: error_scaled.py (one binarization at the F-max threshold, distance cutoffs absolute / object size /
#              image size, error types) for samba, selfreformer, vstpp, vscode, mdsam on the five benchmarks
#   task 5:    outline_sameobj.py (Table 5 / S44 comparison on images where both masks segment the same object)
#              for samba and selfreformer
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
mkdir -p $UP/dec10
T=$SLURM_ARRAY_TASK_ID
MODELS=(samba selfreformer vstpp vscode mdsam)
if [ $T -le 4 ]; then
  M=${MODELS[$T]}
  $PY scripts/error_scaled.py --sod-model $M --workers 32
  cp results/error_robust/${M}_scaled.json $UP/dec10/
else
  $PY scripts/outline_sameobj.py --models samba selfreformer --workers 32
  cp results/review2/outline_sameobj.json $UP/dec10/
fi
echo D10AN_DONE
