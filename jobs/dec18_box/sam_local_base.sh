#!/bin/bash
# Dec 18 (local RTX 6000 Ada): same-card baseline, the paper's prompt mask_zoom rerun with suffix _chk18 on the
# remaining tuning sets, the benchmarks and Samba's SOC-Val (MSOD was done in sam_local.sh).
set -e
cd /c/Users/oveksler/Home/Projects/VS/sod_sam
PY=.venv/Scripts/python.exe
echo "START $(date -u +%FT%H:%M:%S) UTC"
for SOD in samba selfreformer; do
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom --suffix _chk18 --datasets MSRA-B4K
  $PY -I scripts/run_sam.py --sod-model $SOD --prompt mask_zoom --suffix _chk18 --save-probs \
      --datasets MSRA-B1K DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS
done
$PY -I scripts/run_sam.py --sod-model samba --prompt mask_zoom --suffix _chk18 --datasets SOC-Val
echo "END $(date -u +%FT%H:%M:%S) UTC"
