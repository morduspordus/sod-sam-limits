#!/bin/bash
#SBATCH -J sod_wbtune
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 48 --mem=200G -t 1:59:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec10_wbtune_%A_%a.log
# Dec 10 reviews (TVC W4, minor 14): the paper's vote (linear unary + paper pairwise, binary, all 5167 tuning images,
# 300 random + 2 x 80, seed 0) retuned with a wider initial search box (scripts/tune2_wide.py). CPU only (ALL).
#   task 0/1: samba / selfreformer at --box-scale 1, the code check: must reproduce the paper's parameters exactly
#   task 2/3: samba / selfreformer at --box-scale 3 (a <= 300, b <= 600, |d| <= 600, sigma <= 148, lam <= 150,
#             c_neg >= -150)
# SMOKE=1: --limit 6 and a short search.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
MODELS=(samba selfreformer samba selfreformer); SCALES=(1 1 3 3)
M=${MODELS[$T]}; S=${SCALES[$T]}
W=48; SEARCH="--n-random 300 --rounds 2 --n-refine 80"; LIM=""; SUF=""
if [ "$SMOKE" = 1 ]; then W=4; SEARCH="--n-random 20 --rounds 2 --n-refine 8"; LIM="--limit 6"; SUF="_lim6"; fi
NAME=${M}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all
P0=results/tune2/$NAME.json; PW=results/tune2_wide/x$S/$NAME$SUF.json
[ -s $P0 ] || { echo "missing $P0"; exit 3; }
echo "T=$T M=$M scale=$S out=$PW"
$PY scripts/tune2_wide.py --box-scale $S --sod-model $M --prompt mask_zoom --datasets MSOD MSRA-B1K MSRA-B4K \
    --unary linear --pairwise paper --output binary --tune-half all $SEARCH --seed 0 --workers $W $LIM
[ -s $PW ] || { echo "missing $PW"; exit 4; }
mkdir -p $UP/dec10/widebox && cp $PW $UP/dec10/widebox/${M}_x$S$SUF.json
if [ $S = 1 ] && [ "$SMOKE" != 1 ]; then
  $PY -c "
import json, sys
a, b = json.load(open('$P0')), json.load(open('$PW'))
print('paper ', a['params']); print('rerun ', b['params'])
ok = a['params'] == b['params'] and abs(a['tune']['Fmax'] - b['tune']['Fmax']) < 1e-12
print('REPRO_MATCH' if ok else 'REPRO_MISMATCH'); sys.exit(0 if ok else 5)"
fi
echo WBTUNE_DONE
