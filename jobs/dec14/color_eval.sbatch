#!/bin/bash
#SBATCH -J sod_coleval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH --array=0-7
#SBATCH -o /u801/oveksler/sodsam/dec14_coleval_%A_%a.log
# Dec 14: the color-model variants of color_tune.sbatch (same task numbering) on the five benchmarks. Rows: the SOD map,
# the paper's vote (its parameters, recomputed) and the variant; maps of the variant saved as col_<name>. Paired
# bootstrap of the variant against the SOD map and the paper's saved vote maps (gc_zoom). CPU only.
# Submit with --dependency=afterok:<color_tune job>.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer); SOD=${SODS[$((T / 4))]}
UNS=(linear+color linear+colagree sod+color sod); UN=${UNS[$((T % 4))]}
PWS=(paper paper potts potts); PW=${PWS[$((T % 4))]}
NAMES=(vcolor vcolagree fcolor fplain); NAME=${NAMES[$((T % 4))]}
REF=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
NEW=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_${UN}_${PW}_binary_all.json
[ -s $REF ] && [ -s "$NEW" ] || { echo "missing $REF or $NEW"; exit 3; }
$PY scripts/fuse_eval.py --sod-model $SOD --prompt mask_zoom --methods sod "v2:$REF" "v2:$NEW" --datasets $BENCH \
    --tag ${SOD}_col_$NAME --workers 32
$PY scripts/save_maps.py --sod-model $SOD --prompt mask_zoom --name col_$NAME --method "v2:$NEW" --datasets $BENCH \
    --workers 32
$PY scripts/bootstrap_ci.py --maps sod=$SOD:sod p=$SOD:gc_zoom c=$SOD:col_$NAME --compare c-sod c-p \
    --datasets $BENCH --tag col_${NAME}_$SOD --workers 32
mkdir -p ~/sodsam/up/dec14
cp results/eval_${SOD}_col_$NAME.json results/bootstrap/col_${NAME}_$SOD.json ~/sodsam/up/dec14/
echo COLEVAL_DONE
