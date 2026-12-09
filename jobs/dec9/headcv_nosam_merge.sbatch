#!/bin/bash
#SBATCH -J sod_hcvnsm
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=16G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9b_hcvnsm_%j.log
# Merge the two folds' test-half maps of the SAM-free cross-fitted head and score the full benchmarks.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
for SOD in samba selfreformer; do
  for d in $BENCH; do
    mkdir -p $SODSAM_OUT/${SOD}_hz_nosam_cv/$d/sod
    cp $SODSAM_OUT/${SOD}_hz_nosam_cvA/$d/sod/*.png $SODSAM_OUT/${SOD}_hz_nosam_cvB/$d/sod/*.png $SODSAM_OUT/${SOD}_hz_nosam_cv/$d/sod/
  done
  $PY scripts/score_maps.py --model ${SOD}_hz_nosam_cv --sub sod --workers 8 --out $UP/score_${SOD}_hz_nosam_cv.json
done
echo HCVNSM_DONE
