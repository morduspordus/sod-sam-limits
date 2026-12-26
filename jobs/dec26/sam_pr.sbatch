#!/bin/bash
#SBATCH -J d26_sampr
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 3:00:00
#SBATCH -a 0-1
#SBATCH -o /u801/oveksler/sodsam/dec26_sampr_%A_%a.log
# Dec 26 (reviews dec26, item 1): SAM 2.1 with the box prompt (mask_zoom_logit_box) and its probability maps, which the
# fusion heads need, into sam_mask_zoom_logit_box_pr (nothing stored is rewritten). Task 0: the out-of-fold Samba maps
# of DUTS-TR (the DUTS-TR heads' training set). Task 1: the three held-out sets (the stored box-prompt masks there have
# no probabilities), then the agreement with the stored masks (mean IoU >= .95, as the Dec 18 and Dec 20 reruns). Both:
# sam_mask_zoom_logit_box_pr of MSOD, MSRA-B1K and the benchmarks is a link to the stored run, which has probabilities.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
twin_lock
T=$SLURM_ARRAY_TASK_ID
for d in $VAL $BENCH; do
  L=$SODSAM_OUT/samba/$d/sam_${P2}_pr
  [ -e $L ] || ln -s sam_$P2 $L 2>/dev/null || true     # the other task may have made it
  count_sam samba $d sam_${P2}_pr 1
done
if [ $T = 0 ]; then
  $RUN scripts/run_sam.py --sod-model samba_oof --prompt $P2 --suffix _pr --save-probs --datasets DUTS-TR
  count_sam samba_oof DUTS-TR sam_${P2}_pr 1
else
  $RUN scripts/run_sam.py --sod-model samba --prompt $P2 --suffix _pr --save-probs --datasets $HELD
  for d in $HELD; do
    count_sam samba $d sam_${P2}_pr 1
    $RUN scripts/dec18_mask_check.py --sod-model samba --dataset $d --a sam_$P2 --b sam_${P2}_pr --min-iou 0.95 \
        --out $UP/maskcheck_pr_$d.json
  done
fi
df -h ~ | tail -1
echo "SAMPR_DONE $T $(TZ=UTC date '+%m-%d %H:%M') UTC"
