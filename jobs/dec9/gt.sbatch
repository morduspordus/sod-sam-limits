#!/bin/bash
#SBATCH -J sod_gt
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=24G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9_gt_%j.log
# Dec 9 reviews (IJCV): SAM 2.1 prompted with the GT mask (zoom-in prompt), outline ceiling.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
$PY scripts/sam_gt_ceiling.py --write-gt --datasets $BENCH
$PY scripts/run_sam.py --sod-model gt --prompt mask_zoom --save-probs --datasets $BENCH 2> $UP/gt_run_sam.err
for d in $BENCH; do echo "$d $(ls $SODSAM_OUT/gt/$d/sam_mask_zoom | grep -c _3_p.png)"; done
$PY scripts/sam_gt_ceiling.py --datasets $BENCH --workers 8
cp results/sam_gt_ceiling/summary.json $UP/sam_gt_ceiling.json
echo GT_DONE
