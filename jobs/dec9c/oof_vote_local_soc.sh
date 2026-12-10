#!/bin/bash
# Experiment 1b, SOC-Val part of oof_vote_local.sh (SOC-Val data and the released Samba's SOC outputs copied from the
# cluster on Dec 10; gc_zoom there is the paper's vote, written by jobs/dec9/soc.sbatch). Run after oof_vote_local.sh.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1
W=14
P0=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
PD=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_paper_binary_all.json
ND=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_none_binary_all.json
for j in $P0 $PD $ND; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
$PY scripts/fuse_eval.py --sod-model samba --prompt mask_zoom --methods sod "v2:$P0" "v2:$PD" "v2:$ND" \
    --datasets SOC-Val --tag samba_oof_vote_soc --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr --method "v2:$PD" --datasets SOC-Val --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr_unary --method "v2:$ND" --datasets SOC-Val --workers $W
$PY scripts/bootstrap_ci.py --maps sod=samba:sod gc=samba:gc_zoom dtr=samba:gc_dtr dtru=samba:gc_dtr_unary \
    --compare dtr-sod dtr-gc dtru-sod dtr-dtru gc-sod --datasets SOC-Val --tag oof_vote_soc --workers $W
echo OOF_VOTE_SOC_DONE
