#!/bin/bash
#SBATCH -J dose_sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_dosesam_%j.log
# Dec 24 (review dec24e M5): SAM 2.1, the paper's prompt (mask_zoom), on a dose level SOD=samba_{obj,col}_fNNN: SAM's
# masks of Samba's maps linked for the clean images (scripts/dec24_dose_seed.py), SAM run on the corrupted ones.
set -e
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
gpu_check
$PY -I scripts/dec24_dose_seed.py --tag $SOD --datasets $TUNE $BENCH
$PY -I scripts/run_sam.py --sod-model $SOD --prompt $P --datasets $TUNE $BENCH
for d in $TUNE $BENCH; do
  t=$(n_ids $d); O=$SODSAM_OUT/$SOD/$d/sam_$P
  n=$(ls $O | grep -c "_3.png$" || true)
  s=$($PY -c "import json; print(len(json.load(open('$O/scores.json'))))")
  echo "$SOD $d masks $n scores $s ids $t"
  [ "$n" = "$t" ] && [ "$s" = "$t" ] || { echo "count mismatch"; exit 5; }
done
echo "DOSESAM_DONE $(TZ=UTC date +%H:%M) UTC"
