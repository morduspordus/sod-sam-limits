#!/bin/bash
#SBATCH -J sod_hqeval
#SBATCH -p ALL -A vision_group --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=96G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec12_hqeval_%j.log
# IJCV Q7, stage 3 (CPU): the HQ-SAM 2 vote on DIS-TE1-4 at 1K (save_maps, as the paper's gc_hr_DIS-VD-1k), scored at
# full resolution (hr_eval) and a paired bootstrap of F^max against the SOD map and the paper's vote (hr_boot).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
res=results/tune2/isnet_DIS-VD-1k_mask_zoom_hq_linear_paper_binary_all.json
[ -s $res ] || { echo "MISSING $res"; exit 3; }
echo "job $SLURM_JOB_ID host $(hostname) $(date +%H:%M)"
TE="DIS-TE1-1k DIS-TE2-1k DIS-TE3-1k DIS-TE4-1k"
$PY scripts/save_maps.py --sod-model isnet --prompt mask_zoom_hq --datasets $TE --method "v2:$res" --name gc_hq_DIS-VD-1k --workers 32
for ds in $TE; do
  n=$(ls $SODSAM_OUT/isnet/$ds/gc_hq_DIS-VD-1k | wc -l); echo "$ds maps $n"; [ "$n" = 500 ] || exit 4
  $PY scripts/hr_eval.py --sod-model isnet --dataset $ds --sub gc_hq_DIS-VD-1k --workers 32 | grep " F="
done
$PY -I scripts/hr_boot.py --sod-model isnet --datasets $TE --subs sod gc_hr_DIS-VD-1k gc_hq_DIS-VD-1k \
    --pairs gc_hq_DIS-VD-1k:sod gc_hq_DIS-VD-1k:gc_hr_DIS-VD-1k gc_hr_DIS-VD-1k:sod --workers 32 \
    --out ~/sodsam/up/dec12/hr_boot_isnet_hq.json
cp results/eval_hr_isnet_DIS-TE*-1k_gc_hq_DIS-VD-1k.json ~/sodsam/up/dec12/
echo "HQEVAL_DONE $(date +%H:%M)"
