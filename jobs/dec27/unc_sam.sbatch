#!/bin/bash
#SBATCH -J d27_uncsam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_uncsam_%j.log
# Dec 27 (review dec26c r3 M1): a point prompt on top of the box prompt for Samba, mask_zoom_logit_box_unc
# (sodsam/sam_prompting.sod_points_unc: positive points in the map's confident object components, negative points in
# its confident background inside the box, none where the map is uncertain), on the tuning images and the benchmarks,
# masks only (the vote uses no probabilities). The vote is then retuned on it with the paper's search (unc_tune.sbatch).
# Smoke first: the 40 images of DUTS-TE-Chk40 into a separate folder (suffix _smoke).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
P=mask_zoom_logit_box_unc
$RUN scripts/run_sam.py --sod-model samba --prompt $P --suffix _smoke --datasets DUTS-TE-Chk40
count_sam samba DUTS-TE-Chk40 sam_${P}_smoke
SETS="MSOD MSRA-B1K MSRA-B4K $BENCH"
$PY -I scripts/run_sam.py --sod-model samba --prompt $P --datasets $SETS
for d in $SETS; do count_sam samba $d sam_$P; done
df -h ~ | tail -1
echo "UNCSAM_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
