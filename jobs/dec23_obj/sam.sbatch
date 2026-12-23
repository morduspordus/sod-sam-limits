#!/bin/bash
#SBATCH -J sod_obj_sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 2:59:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec23_objsam_%A_%a.log
# Dec 23: SAM 2.1 with the paper's prompt (mask_zoom) on samba_obj's maps, masks and scores only.
#   task 0 MSOD MSRA-B1K MSRA-B4K, 1 DUTS-TE ECSSD, 2 DUT-OMRON, 3 PASCAL-S HKU-IS
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
DSETS=("MSOD MSRA-B1K MSRA-B4K" "DUTS-TE ECSSD" "DUT-OMRON" "PASCAL-S HKU-IS")
DS=${DSETS[$SLURM_ARRAY_TASK_ID]}
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC DS=$DS"
gpu_check
for d in $DS; do
  t=$(n_ids $d); n=$(ls $SODSAM_OUT/$SOD/$d/sod | grep -c "\.png$" || true)
  echo "$SOD $d sod maps $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch (sod maps)"; exit 5; }
done
$PY -I scripts/run_sam.py --sod-model $SOD --prompt $P --datasets $DS
for d in $DS; do
  t=$(n_ids $d); O=$SODSAM_OUT/$SOD/$d/sam_$P
  n=$(ls $O | grep -c "_3.png$" || true)
  s=$($PY -c "import json; print(len(json.load(open('$O/scores.json'))))")
  echo "$SOD $d masks $n scores $s ids $t $(du -sh $O | cut -f1)"
  [ "$n" = "$t" ] && [ "$s" = "$t" ] || { echo "count mismatch"; exit 5; }
done
df -h ~ | tail -1
echo "OBJSAM_DONE $(TZ=UTC date +%H:%M) UTC"
