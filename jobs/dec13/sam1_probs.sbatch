#!/bin/bash
#SBATCH -J sod_sam1p
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec13_sam1p_%j.log
# Dec 13c reviews (TPAMI W2, IJCV W1): the frozen single-mask output of SAM 2.1 with the paper's zoom-in prompt
# (what the fine-tuned decoder starts from), now with its probability map, Samba, five benchmarks. Written to
# sam_mask_zoom1_p (the existing binary-only sam_mask_zoom1 is left untouched). Resumable through scores.json.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
$PY -I scripts/run_sam.py --sod-model samba --prompt mask_zoom1 --suffix _p --save-probs --datasets $BENCH
for d in $BENCH; do
  n=$(ls $SODSAM_OUT/samba/$d/sam_mask_zoom1_p | grep -c "_1_p.png" || true)
  echo "$d $n probability maps"
done
echo "SAM1P_DONE $(date +%H:%M)"
