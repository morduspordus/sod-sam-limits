#!/bin/bash
#SBATCH -J sod_sam1ev
#SBATCH -p VISION -A vision_group -q vision
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=32G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec13_sam1ev_%j.log
# After sam1_probs.sbatch: score the frozen single-mask probability map exactly as the decoders' maps (review2.py
# --extra, records at the 11 thresholds), tag p_sam1. The maps are linked as a model dir samba_sam1frozen/<ds>/sod.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
for d in $BENCH; do
  src=$SODSAM_OUT/samba/$d/sam_mask_zoom1_p
  dst=$SODSAM_OUT/samba_sam1frozen/$d/sod
  mkdir -p $dst
  for f in $src/*_1_p.png; do b=$(basename $f _1_p.png); ln -sf $f $dst/$b.png; done
  n=$(ls $dst | wc -l); m=$(ls $SODSAM_OUT/samba/$d/sod | grep -c ".png" || true)
  echo "$d linked $n of $m"
  [ "$n" -ge "$m" ] || { echo "missing maps on $d"; exit 3; }
done
$PY -I scripts/review2.py --sod-model samba --prompt mask_zoom --out-tag p_sam1 --datasets $BENCH --workers 8 \
    --extra sam1=samba_sam1frozen
mkdir -p ~/sodsam/up/dec13
tar cf ~/sodsam/up/dec13/review2_p_sam1_samba.tar -C results/review2 p_sam1
echo "SAM1EV_DONE $(date +%H:%M)"
