#!/bin/bash
#SBATCH -J sod_p2sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008
#SBATCH -c 6 --mem=32G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec20_p2sam_%A_%a.log
# Dec 20: SAM 2.1 with P2 (mask_zoom_logit_box) on MSRA-B4K, now with the probability maps that the fusion head needs
# (the Dec 18 run kept none there). Into ~/sodsam/out_p2, then compared with the stored Dec 18 masks
# (dec18_mask_check.py, mean IoU >= .95, as the Dec 18 rerun check). task 0/1 samba/selfreformer.
source ~/sodsam/code_dec18/jobs/dec20_p2/common.sh
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer); SOD=${SODS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
gpu_check
make_tree $SOD
$PY -I scripts/run_sam.py --sod-model $SOD --prompt $P2 --save-probs --datasets MSRA-B4K
O=$SODSAM_OUT/$SOD/MSRA-B4K/sam_$P2
t=$($PY -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('MSRA-B4K')))")
n=$(ls $O | grep -c "_3.png$" || true); np_=$(ls $O | grep -c "_3_p.png$" || true)
s=$($PY -c "import json; print(len(json.load(open('$O/scores.json'))))")
echo "$SOD MSRA-B4K masks $n probs $np_ scores $s ids $t $(du -sh $O | cut -f1)"
[ "$n" = "$t" ] && [ "$np_" = "$t" ] && [ "$s" = "$t" ] || { echo "count mismatch"; exit 5; }
$PY -I scripts/dec18_mask_check.py --sod-model $SOD --dataset MSRA-B4K --a sam_${P2}_stored --b sam_$P2 \
    --min-iou 0.95 --out results/dec20_p2/maskcheck_${SOD}_MSRA-B4K.json
cp results/dec20_p2/maskcheck_${SOD}_MSRA-B4K.json $UP/
df -h ~ | tail -1
echo "P2SAM_DONE $(TZ=UTC date +%H:%M) UTC"
