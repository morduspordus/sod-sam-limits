#!/bin/bash
# Experiment 1b, local run of oof_vote_tune.sbatch + oof_vote_eval.sbatch (the cluster queue was full): the paper's
# vote (linear unary + paper pairwise terms, binary) and its unary-only version tuned on the out-of-fold Samba maps
# of DUTS-TR (zoom-in prompt, 300 random + 2 x 80, seed 0, 14 workers as for the paper's vote), then applied to the
# released Samba maps of the five benchmarks with paired bootstraps. SOC-Val is not local (evaluated on the cluster).
# One step at a time, 14 workers (local cap 16).
set -e
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
export CUDA_VISIBLE_DEVICES=-1
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
W=14
D=output/samba_oof/DUTS-TR
if [ ! -s $D/sam_mask_zoom/scores.json ]; then
  while ssh.exe watgpu 'pgrep -f "[t]ar cf /u801/oveksler/sodsam/samba_oof_dtr.tar" >/dev/null'; do sleep 60; done
  scp.exe watgpu:sodsam/samba_oof_dtr.tar output/
  tar xf output/samba_oof_dtr.tar -C output
  rm output/samba_oof_dtr.tar
fi
ns=$(ls $D/sod | wc -l); nm=$(ls $D/sam_mask_zoom | grep -c -E "_[123]\.png$"); np=$(ls $D/sam_mask_zoom | grep -c "_p\.png$")
echo "local DUTS-TR out-of-fold: sod $ns, masks $nm, probs $np"
[ "$ns" = 10524 ] && [ "$nm" = 31572 ] && [ "$np" = 31572 ] || { echo "COUNT MISMATCH"; exit 3; }
for P in none paper; do
  J=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_${P}_binary_all.json
  [ -s $J ] || $PY scripts/tune2.py --sod-model samba_oof --prompt mask_zoom --datasets DUTS-TR --unary linear \
      --pairwise $P --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $W
  [ -s $J ] || { echo "missing $J"; exit 4; }
  echo "TUNED $P"
done
P0=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
PD=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_paper_binary_all.json
ND=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_none_binary_all.json
$PY scripts/fuse_eval.py --sod-model samba --prompt mask_zoom --methods sod "v2:$P0" "v2:$PD" "v2:$ND" \
    --datasets $BENCH --tag samba_oof_vote --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_p0 --method "v2:$P0" --datasets $BENCH --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr --method "v2:$PD" --datasets $BENCH --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr_unary --method "v2:$ND" --datasets $BENCH --workers $W
$PY scripts/bootstrap_ci.py --maps sod=samba:sod gc=samba:gc_p0 dtr=samba:gc_dtr dtru=samba:gc_dtr_unary \
    --compare dtr-sod dtr-gc dtru-sod dtr-dtru gc-sod --datasets $BENCH --tag oof_vote --workers $W
$PY scripts/fuse_eval.py --sod-model samba_oof --prompt mask_zoom --methods sod "v2:$PD" "v2:$ND" --datasets DUTS-TR \
    --tag samba_oof_dtr --workers $W
echo OOF_VOTE_LOCAL_DONE
