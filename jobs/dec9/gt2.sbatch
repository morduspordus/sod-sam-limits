#!/bin/bash
#SBATCH -J sod_gt2
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=24G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9b_gt2_%j.log
# Round-4 reviews: stronger ground-truth prompts for SAM (the GT as +-10 logits with the zoom-in crop, and the GT's
# box together with the GT mask), scored as sam_gt_ceiling.py scores the paper's prompt.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
$PY scripts/run_sam.py --sod-model gt --prompt mask_zoom_binary box_mask --save-probs --datasets $BENCH 2> $UP/gt2_run_sam.err
for p in mask_zoom_binary box_mask; do
  $PY scripts/sam_gt_ceiling.py --prompt $p --datasets $BENCH --workers 8
  cp results/sam_gt_ceiling/summary_$p.json $UP/sam_gt_ceiling_$p.json
done
echo GT2_DONE
