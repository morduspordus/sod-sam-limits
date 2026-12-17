#!/bin/bash
# Dec 18 (local RTX 6000 Ada, approved by the user): the SAM 2.1 runs of the box-prompt experiment on the local GPU,
# one process. First the paper's prompt rerun on MSOD compared with the stored masks, then P1/P2 for both SOD models.
# SelfReformer's SOC-Val runs once its SOD maps are downloaded (separate call).
set -e
cd /c/Users/oveksler/Home/Projects/VS/sod_sam
PY=.venv/Scripts/python.exe
echo "START $(date -u +%FT%H:%M:%S) UTC"
for SOD in samba selfreformer; do
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom --suffix _chk18 --save-probs --datasets MSOD
  $PY -I scripts/dec18_mask_check.py --sod-model $SOD --dataset MSOD --a sam_mask_zoom --b sam_mask_zoom_chk18 \
      --min-iou 0.95 --out results/dec18_boxprompt/maskcheck_${SOD}_MSOD.json
done
for SOD in samba selfreformer; do
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom_box mask_zoom_logit_box --datasets MSRA-B4K
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom_box mask_zoom_logit_box --save-probs --datasets MSOD MSRA-B1K
done
echo "TUNESETS_DONE $(date -u +%FT%H:%M:%S) UTC"
for SOD in samba selfreformer; do
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom_box mask_zoom_logit_box --save-probs \
      --datasets DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS
done
echo "BENCH_DONE $(date -u +%FT%H:%M:%S) UTC"
$PY -I scripts/run_sam.py --sod-model samba --prompt mask_zoom_box mask_zoom_logit_box --datasets SOC-Val
echo "END $(date -u +%FT%H:%M:%S) UTC"
