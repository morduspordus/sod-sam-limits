#!/bin/bash
# Experiment 5 check: the earlier "table + SOD confidence" fits (and its veto / band extensions) were tuned with an
# earlier code version (old params score .9179 vs stored .9188 on the tuning set for Samba). Re-evaluate them on the
# five benchmarks with the current code so the supplement rows reproduce. 8 workers per SOD model (16 total).
set -e
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1
T=results/tune2
for sod in samba selfreformer; do
  $PY scripts/fuse_eval.py --sod-model $sod --prompt mask_soft --workers 8 --tag ${sod}_table_lin_recheck \
      --neg-prompt mask_inv --methods \
      v2:$T/${sod}_MSOD+MSRA-B1K_mask_soft_table_lin_paper_binary_all.json \
      v2:$T/${sod}_MSOD+MSRA-B1K_mask_soft-neg-mask_inv_table_lin+veto_paper_binary_all.json \
      v2:$T/${sod}_MSOD+MSRA-B1K_mask_soft_table_lin+band_paper_binary_all.json \
      > results/dec9c_exp5_recheck_$sod.log 2>&1 &
done
wait
echo RECHECK_DONE
