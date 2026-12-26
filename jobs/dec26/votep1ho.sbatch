#!/bin/bash
#SBATCH -J d26_votep1
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=48G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec26_votep1_%j.log
# Dec 26: the paper's vote (the paper's tune2 json, as dec23_heldout_eval.py computes it on the fly) saved as gc_zoom on
# the three held-out sets, so that dec26_rungs.py reads every rung from maps. Checked there against heldout_holm.json.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_zoom \
    --method "v2:$HOME/sodsam/code_dec9/results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json" \
    --datasets $HELD --workers 8
for d in $HELD; do echo "samba $d $(ls $SODSAM_OUT/samba/$d/gc_zoom | wc -l) of $(n_ids $d)"; done
echo "VOTEP1_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
