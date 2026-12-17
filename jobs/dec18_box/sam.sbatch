#!/bin/bash
#SBATCH -J sod_b18sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 1:59:00
#SBATCH --array=0-3%2
#SBATCH -o /u801/oveksler/sodsam/dec18_sam_%A_%a.log
# Dec 18 (CVIU reviews: box + mask prompting): SAM 2.1 (Hiera-L) with the zoom-in prompt plus the box of the thresholded
# SOD map in the crop's coordinates, P1 = mask_zoom_box (the paper's encoding) and P2 = mask_zoom_logit_box (2 logit s),
# three masks each, on the vote's tuning sets, the five benchmarks and SOC-Val. Probabilities are kept where the outline
# analysis needs them (MSOD, MSRA-B1K, benchmarks), not on MSRA-B4K and SOC-Val (disk).
# task 0/1 samba/selfreformer: first a rerun of the paper's prompt on MSOD (--suffix _chk18) compared with the stored
#          masks (dec18_mask_check.py), then MSOD MSRA-B1K ECSSD PASCAL-S (+probs) and MSRA-B4K SOC-Val
# task 2/3 samba/selfreformer: DUTS-TE DUT-OMRON HKU-IS (+probs)
source ~/sodsam/code_dec18/jobs/dec18_box/common.sh
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer samba selfreformer); SOD=${SODS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
gpu_check
if [ $T -le 1 ]; then
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom --suffix _chk18 --save-probs --datasets MSOD
  $PY -I scripts/dec18_mask_check.py --sod-model $SOD --dataset MSOD --a sam_mask_zoom --b sam_mask_zoom_chk18 \
      --min-iou 0.95 --out results/dec18_boxprompt/maskcheck_${SOD}_MSOD.json
  cp results/dec18_boxprompt/maskcheck_${SOD}_MSOD.json $UP/
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom_box mask_zoom_logit_box --save-probs \
      --datasets MSOD MSRA-B1K ECSSD PASCAL-S
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom_box mask_zoom_logit_box --datasets MSRA-B4K SOC-Val
  SETS="MSOD MSRA-B1K ECSSD PASCAL-S MSRA-B4K SOC-Val"
else
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom_box mask_zoom_logit_box --save-probs \
      --datasets DUTS-TE DUT-OMRON HKU-IS
  SETS="DUTS-TE DUT-OMRON HKU-IS"
fi
for d in $SETS; do
  t=$($PY -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$d')))")
  for p in mask_zoom_box mask_zoom_logit_box; do
    O=$SODSAM_OUT/$SOD/$d/sam_$p
    n=$(ls $O | grep -c "_3.png$" || true)
    s=$($PY -c "import json; print(len(json.load(open('$O/scores.json'))))")
    echo "$SOD $d $p masks $n scores $s ids $t $(du -sh $O | cut -f1)"
    [ "$n" = "$t" ] && [ "$s" = "$t" ] || { echo "count mismatch"; exit 5; }
  done
done
df -h ~ | tail -1
echo "B18SAM_DONE $(TZ=UTC date +%H:%M) UTC"
