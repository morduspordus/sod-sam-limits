#!/bin/bash
#SBATCH -J sod_b4kz
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=24G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9_b4kz_%j.log
# The zoom-in SAM masks and probabilities of MSRA-B4K (the head's training set) are no longer on the cluster;
# recompute them for both SOD models (needed by head_emb.sbatch and the permuted-SAM null).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
for m in samba selfreformer; do
  $PY scripts/run_sam.py --sod-model $m --prompt mask_zoom --save-probs --datasets MSRA-B4K 2> $UP/b4kz_$m.err
  echo "$m MSRA-B4K: $(ls $SODSAM_OUT/$m/MSRA-B4K/sam_mask_zoom | grep -c _3_p.png) of 3950"
done
echo B4KZ_DONE
