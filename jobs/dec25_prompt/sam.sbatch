#!/bin/bash
#SBATCH -J psweep_sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -a 0-3
#SBATCH -o /u801/oveksler/sodsam/dec25_psweep_sam_%A_%a.log
# Dec 25 (reviews dec25b r1, r3, r4): the prompt chosen on the tuning images from a declared family. Four mask encodings
# of the zoom-in prompt already run on MSOD, MSRA-B1K and the benchmarks need SAM on MSRA-B4K too (run_sam.py skips what
# exists): 0 mask_zoom_binary, 1 mask_zoom_logit, 2 mask_zoom_signed, 3 mask_zoom_pts.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
source ~/sodsam/code_dec18/jobs/dec25_twin.sh
twin_lock
P=(mask_zoom_binary mask_zoom_logit mask_zoom_signed mask_zoom_pts); P=${P[$SLURM_ARRAY_TASK_ID]}
$PY -I scripts/run_sam.py --sod-model samba --prompt $P --save-probs --datasets MSOD MSRA-B1K MSRA-B4K $BENCH
for d in MSOD MSRA-B1K MSRA-B4K $BENCH; do
  n=$(ls $SODSAM_OUT/samba/$d/sam_$P | grep -c "_1.png$"); m=$($PY -I -c "import sys; sys.path.insert(0,'.'); from sodsam import data; print(len(data.list_ids('$d')))")
  echo "$P $d masks $n ids $m"; [ "$n" -ge "$m" ] || { echo "incomplete $d"; exit 4; }
done
echo "PSWEEP_SAM_DONE $P $(TZ=UTC date +%H:%M) UTC"
