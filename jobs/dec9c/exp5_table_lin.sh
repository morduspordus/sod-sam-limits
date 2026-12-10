#!/bin/bash
# Experiment 5 (round-5 reviews): "table + SOD confidence" (fusion2 unary table_lin, plain prompt) retuned with a
# search about 3.6 times larger than before (900 random settings + 3 rounds of 300; before 300 + 2 x 100), warm-
# started from both reference rules (table and linear), seed 1 (file names carry _seed1, the old results stay),
# then evaluated on the five benchmarks. Local, 6 workers per SOD model (two in parallel = 12 <= 16).
set -e
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1
run() {
  sod=$1
  $PY scripts/tune2.py --sod-model $sod --prompt mask_soft --datasets MSOD MSRA-B1K --unary table_lin --pairwise paper \
      --output binary --tune-half all --n-random 900 --rounds 3 --n-refine 300 --workers 6 --seed 1 \
      --init results/tune2/${sod}_MSOD+MSRA-B1K_mask_soft_table_paper_binary_all.json \
             results/tune2/${sod}_MSOD+MSRA-B1K_mask_soft_linear_paper_binary_all.json
  $PY scripts/fuse_eval.py --sod-model $sod --prompt mask_soft --workers 6 --tag ${sod}_table_lin_seed1 \
      --methods sod v2:results/tune2/${sod}_MSOD+MSRA-B1K_mask_soft_table_lin_paper_binary_all_seed1.json
  echo "EXP5 $sod DONE"
}
for sod in ${@:-samba selfreformer}; do
  run $sod > results/dec9c_exp5_$sod.log 2>&1 &
done
wait
echo EXP5_ALL_DONE
