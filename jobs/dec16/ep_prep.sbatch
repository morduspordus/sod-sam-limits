#!/bin/bash
#SBATCH -J sod_ep16prep
#SBATCH -p VISION -A vision_group --qos=vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec16_epprep_%A_%a.log
# Dec 16 (reviewer M6): one fold-A Samba checkpoint as the SOD model $MODEL (e.g. samba_A_ep30) on all datasets, as
# half_prep.sbatch did for samba_halfA: its maps in ~/samba/preds_ep/$TAG (ep_pred.sbatch; MSRA-B1K and MSRA-B4K
# taken from its MSRA-B maps), imported with run_sod.py --import-dir, then SAM 2.1's zoom-in prompt with
# probabilities. Env: MODEL, TAG. Task 0: the tuning sets + DUTS-TE; task 1: the other four benchmarks.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
[ -n "$MODEL" ] && [ -n "$TAG" ] || { echo "set MODEL and TAG"; exit 2; }
gpu_check
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC: $MODEL from $TAG"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then SETS="MSOD MSRA-B1K MSRA-B4K DUTS-TE"; else SETS="ECSSD DUT-OMRON PASCAL-S HKU-IS"; fi
PRED=~/samba/preds_ep/$TAG
IMP=~/samba/preds_ep/${TAG}_import
O=$SODSAM_OUT/$MODEL
mkdir -p $O
for d in $SETS; do
  if [ -L $O/$d ]; then echo "$O/$d is a link"; exit 3; fi
done
SETS="$SETS" IMP=$IMP PRED=$PRED $PY - <<'EOF'
import os
import sys
from pathlib import Path
sys.path.insert(0, ".")
from sodsam import data
imp, pred = Path(os.environ["IMP"]), Path(os.environ["PRED"])
for ds in os.environ["SETS"].split():
    src_dir = pred / ("MSRA-B" if ds in ("MSRA-B1K", "MSRA-B4K") else ds) / "Mamba"
    dst = imp / ds
    dst.mkdir(parents=True, exist_ok=True)
    ids = data.list_ids(ds)
    for id_ in ids:
        src = src_dir / f"{id_}.png"
        assert src.exists(), src
        lnk = dst / f"{id_}.png"
        if lnk.is_symlink() or lnk.exists():
            lnk.unlink()
        lnk.symlink_to(src)
    print(f"{ds}: linked {len(ids)} maps from {src_dir}", flush=True)
EOF
$PY scripts/run_sod.py --model $MODEL --import-dir $IMP --datasets $SETS 2>&1 | tr '\r' '\n' | grep -v "it/s\]" || true
for d in $SETS; do
  n=$(ls $O/$d/sod | wc -l); m=$(ls $IMP/$d | wc -l); echo "$d imported $n of $m"; [ "$n" = "$m" ] || exit 6
done
$PY scripts/run_sam.py --sod-model $MODEL --prompt mask_zoom --save-probs --datasets $SETS 2>&1 | tr '\r' '\n' | grep -v "it/s\]" || true
for d in $SETS; do
  n=$(ls $O/$d/sod | wc -l); s=$(ls $O/$d/sam_mask_zoom | grep -c "_[123]_p.png$" || true)
  echo "$d sam prob maps $s (expected $((3 * n)))"; [ "$s" = $((3 * n)) ] || exit 7
  [ -s $O/$d/sam_mask_zoom/scores.json ] || { echo "missing scores.json for $d"; exit 7; }
done
echo "EPPREP_DONE $(TZ=UTC date +%H:%M) UTC"
