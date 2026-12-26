#!/bin/bash
#SBATCH -J ctrl_cmp
#SBATCH -p ALL --qos=normal
#SBATCH -w watgpu508
#SBATCH -c 8 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_ctrl_cmp_%j.log
# Dec 25 (reviews dec25b): DINOv2 and fresh-decoder controls against their counterparts (scripts/dec25_ctrl_compare.py),
# nested over runs, F^max and validation thresholds, five benchmarks and three held-out sets. CPU, 8 CPUs, pinned to
# watgpu508 (watgpu1008 and watgpu1109 stalled on these PNG reads on Dec 25). SMOKE=<n> for a quick logic test.
set -e
export CODE=code_dec18
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
mkdir -p results/dec24_heldout_holm
for f in heldout_holm.json heldout_holm_ftune.json; do
  [ -s results/dec24_heldout_holm/$f ] || cp ~/sodsam/code_dec23/results/dec24_heldout_holm/$f results/dec24_heldout_holm/
  cmp results/dec24_heldout_holm/$f ~/sodsam/code_dec23/results/dec24_heldout_holm/$f
done
$PY -I scripts/dec25_ctrl_compare.py --workers 8 ${SMOKE:+--smoke $SMOKE}
if [ -z "$SMOKE" ]; then mkdir -p $UP; cp results/dec25_ctrl_compare/ctrl_compare.json $UP/; fi
echo "CTRL_CMP_DONE ${SMOKE:+smoke }$(TZ=UTC date +%H:%M) UTC"
