#!/bin/bash
#SBATCH -J sod_b1eval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 16 --mem=64G -t 1:30:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec11_b1eval_%A_%a.log
# Dec 11 reviews: the beta^2 = 1 vote (beta1_tune.sbatch) on the five benchmarks, all scored with beta^2 = 1. Rows: the
# SOD map, the paper's vote (its parameters, recomputed) and the retuned vote. Maps of the retuned vote are saved as
# gc_beta1. Paired bootstrap of b-sod, p-sod and b-p, where p = the paper's saved vote maps (gc_zoom). CPU only.
# Submit with --dependency=afterok:<beta1_tune job>.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1 SODSAM_BETA2=1
SODS=(samba selfreformer); SOD=${SODS[$SLURM_ARRAY_TASK_ID]}
REF=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
NEW=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_beta1.json
[ -s $REF ] && [ -s $NEW ] || { echo "missing $REF or $NEW"; exit 3; }
$PY scripts/fuse_eval.py --sod-model $SOD --prompt mask_zoom --methods sod "v2:$REF" "v2:$NEW" --datasets $BENCH \
    --tag ${SOD}_beta1 --workers 16
$PY scripts/save_maps.py --sod-model $SOD --prompt mask_zoom --name gc_beta1 --method "v2:$NEW" --datasets $BENCH --workers 16
$PY scripts/bootstrap_ci.py --maps sod=$SOD:sod p=$SOD:gc_zoom b=$SOD:gc_beta1 --compare b-sod p-sod b-p \
    --datasets $BENCH --tag beta1_$SOD --workers 16
mkdir -p ~/sodsam/up/dec11
cp results/eval_${SOD}_beta1.json results/bootstrap/beta1_$SOD.json ~/sodsam/up/dec11/
echo B1EVAL_DONE
