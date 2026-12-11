#!/bin/bash
#SBATCH -J sod_wbeval
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 48 --mem=200G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec10_wbeval_%A_%a.log
# Dec 10 reviews: evaluate the wide-box vote (widebox_tune.sbatch, --box-scale 3) against the paper's vote on the
# five benchmarks and SOC-Val, as the paper's vote is evaluated (fuse_eval.py, v2 methods), then paired bootstraps
# from saved maps. The paper's vote maps are regenerated under a new name (gc_p0w), so no existing map is touched.
# CPU only (ALL). task 0: samba, 1: selfreformer. Submit with --dependency=afterok:<widebox_tune job>.
# SMOKE=1: the _lim6 smoke tuning, ECSSD only, _smoke names.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
W=48
MODELS=(samba selfreformer); M=${MODELS[$SLURM_ARRAY_TASK_ID]}
NAME=${M}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all
DS="$BENCH SOC-Val"; SUF=""; MS=""; TAG=widebox_$M
if [ "$SMOKE" = 1 ]; then DS=ECSSD; SUF="_lim6"; MS="_smoke"; TAG=${TAG}_smoke; fi
P0=results/tune2/$NAME.json; PW=results/tune2_wide/x3/$NAME$SUF.json
for j in $P0 $PW; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
echo "M=$M P0=$P0 PW=$PW DS=$DS"
$PY scripts/fuse_eval.py --sod-model $M --prompt mask_zoom --methods sod "v2:$P0" "v2:$PW" --datasets $DS \
    --tag $TAG --workers $W
$PY scripts/save_maps.py --sod-model $M --prompt mask_zoom --name gc_p0w$MS --method "v2:$P0" --datasets $DS --workers $W
$PY scripts/save_maps.py --sod-model $M --prompt mask_zoom --name gc_wide$MS --method "v2:$PW" --datasets $DS --workers $W
$PY scripts/bootstrap_ci.py --maps sod=$M:sod gc=$M:gc_p0w$MS wide=$M:gc_wide$MS --compare wide-gc wide-sod gc-sod \
    --datasets $DS --tag $TAG --workers 16
mkdir -p $UP/dec10/widebox
cp results/eval_$TAG.json $UP/dec10/widebox/
cp results/bootstrap/$TAG.json $UP/dec10/widebox/${TAG}_boot.json
echo WBEVAL_DONE
