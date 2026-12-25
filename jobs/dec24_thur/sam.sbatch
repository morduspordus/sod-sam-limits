#!/bin/bash
#SBATCH -J thur_sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -a 0-3
#SBATCH -o /u801/oveksler/sodsam/dec24_thur_sam_%A_%a.log
# Dec 24, THUR15K stage 2: SAM 2.1 with the paper's prompt (probabilities saved, for the heads) and the box prompt, for
# Samba (tasks 0, 1) and SelfReformer (2, 3), as dec23_heldout/gpu.sbatch step 2.
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
gpu_check
T=$SLURM_ARRAY_TASK_ID
M=$([ $T -le 1 ] && echo samba || echo selfreformer)
if [ $((T % 2)) = 0 ]; then P=mask_zoom; X=--save-probs; else P=mask_zoom_logit_box; X=""; fi
$RUN scripts/run_sam.py --sod-model $M --prompt $P $X --datasets $DS
O=$SODSAM_OUT/$M/$DS/sam_$P; t=$(n_ids $DS)
n=$(ls $O | grep -c "_3.png$" || true); s=$($PY -c "import json; print(len(json.load(open('$O/scores.json'))))")
echo "$M $P masks $n scores $s ids $t"; [ "$n" = "$t" ] && [ "$s" = "$t" ] || { echo "count mismatch"; exit 5; }
echo "THUR_SAM_DONE $(TZ=UTC date +%H:%M) UTC"
