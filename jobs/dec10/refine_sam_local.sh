#!/bin/bash
# Dec 10 question: do dense CRF / graph-cut refinement of SAM's three masks before the fusion help? Local, CPU only,
# at most 12 workers at a time (local cap 16). Stages per SOD model: grid-tune each refinement on 300 tuning images,
# refine MSOD + MSRA-B1K + the five benchmarks, oracle on original vs refined masks, the paper's vote retuned on
# MSOD + MSRA-B1K with refined masks (same search as the paper's ablations: 300 random + 2 x 80, seed 0), evaluation
# on the benchmarks against the vote tuned on the same images with SAM's own masks, and paired bootstraps.
set -e
export CUDA_VISIBLE_DEVICES=-1
cd /c/Users/oveksler/Home/Projects/VS/sod_sam
PY=.venv/Scripts/python.exe
W=12
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
for SOD in samba selfreformer; do
  REF=results/tune2/${SOD}_MSOD+MSRA-B1K_mask_zoom_linear_paper_binary_all.json
  [ -s $REF ] || { echo "missing $REF"; exit 3; }
  for M in crf gc; do
    [ -s results/dec10/refine/${SOD}_${M}_grid.json ] || $PY scripts/refine_sam_masks.py --sod-model $SOD --method $M --tune --workers $W
    [ -s results/dec10/refine/${SOD}_${M}_params.json ] || $PY scripts/refine_sam_masks.py --sod-model $SOD --method $M --workers $W
    echo "REFINED $SOD $M"
  done
  $PY scripts/oracle.py --sod-model $SOD --prompt mask_zoom --workers $W > results/dec10/refine/oracle_${SOD}_orig.txt
  for M in crf gc; do
    $PY scripts/oracle.py --sod-model $SOD --prompt mask_zoom_$M --workers $W > results/dec10/refine/oracle_${SOD}_$M.txt
    NEW=results/tune2/${SOD}_MSOD+MSRA-B1K_mask_zoom_${M}_linear_paper_binary_all.json
    [ -s $NEW ] || $PY scripts/tune2.py --sod-model $SOD --prompt mask_zoom_$M --datasets MSOD MSRA-B1K --unary linear \
        --pairwise paper --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $W
    [ -s $NEW ] || { echo "missing $NEW"; exit 4; }
    echo "TUNED $SOD $M"
  done
  $PY scripts/fuse_eval.py --sod-model $SOD --prompt mask_zoom --methods sod "v2:$REF" --datasets $BENCH \
      --tag ${SOD}_refine_ref --workers $W
  $PY scripts/save_maps.py --sod-model $SOD --prompt mask_zoom --name gc_b1k --method "v2:$REF" --datasets $BENCH --workers $W
  for M in crf gc; do
    NEW=results/tune2/${SOD}_MSOD+MSRA-B1K_mask_zoom_${M}_linear_paper_binary_all.json
    $PY scripts/fuse_eval.py --sod-model $SOD --prompt mask_zoom_$M --methods "v2:$NEW" --datasets $BENCH \
        --tag ${SOD}_refine_$M --workers $W
    $PY scripts/save_maps.py --sod-model $SOD --prompt mask_zoom_$M --name gc_b1k_$M --method "v2:$NEW" --datasets $BENCH --workers $W
  done
  $PY scripts/bootstrap_ci.py --maps sod=$SOD:sod ref=$SOD:gc_b1k crf=$SOD:gc_b1k_crf gc=$SOD:gc_b1k_gc \
      --compare crf-ref gc-ref crf-sod gc-sod ref-sod --datasets $BENCH --tag refine_$SOD --workers $W
  echo "EVAL_DONE $SOD"
done
echo REFINE_CHAIN_DONE
