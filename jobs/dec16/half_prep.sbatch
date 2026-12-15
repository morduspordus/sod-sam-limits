#!/bin/bash
#SBATCH -J sod_h16prep
#SBATCH -p VISION -A vision_group --qos=vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec16_halfprep_%A_%a.log
# Dec 16 (CVIU review: strength or architecture?): the Samba model retrained on one half of DUTS-TR, fold A (even
# positions of the sorted DUTS-TR list, epoch 50, checkpoints/oof/samba_A_ep50.pth, ~/sodsam/samba_fold.sbatch), as
# the SOD model "samba_halfA" on ALL datasets (no links to the released Samba): its maps of the benchmarks, MSOD and
# MSRA-B1K (~/samba/preds_oof/foldA, made with samba_fold.sbatch) and of MSRA-B4K (taken from its MSRA-B maps,
# ~/samba/preds_half/foldA/MSRA-B, made with dec12/half_prep.sbatch), imported as the paper imports Samba's maps
# (run_sod.py --import-dir), then SAM 2.1's zoom-in prompt with probabilities (run_sam.py), as for every SOD model.
# Task 0: the tuning sets + DUTS-TE; task 1: the other four benchmarks.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
[ -s ~/samba/Samba/checkpoints/oof/samba_A_ep50.pth ] || { echo "missing fold A checkpoint"; exit 3; }
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then SETS="MSOD MSRA-B1K MSRA-B4K DUTS-TE"; else SETS="ECSSD DUT-OMRON PASCAL-S HKU-IS"; fi
IMP=~/samba/preds_halfA_import
O=$SODSAM_OUT/samba_halfA
mkdir -p $O
for d in $SETS; do
  if [ -L $O/$d ]; then echo "$O/$d is a link"; exit 3; fi
done
SETS="$SETS" IMP=$IMP $PY - <<'EOF'
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sodsam import data
imp = Path(os.environ["IMP"])
oof = Path.home() / "samba" / "preds_oof" / "foldA"
half = Path.home() / "samba" / "preds_half" / "foldA" / "MSRA-B" / "Mamba"
for ds in os.environ["SETS"].split():
    src_dir = half if ds == "MSRA-B4K" else oof / ds / "Mamba"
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
    if ds == "MSRA-B1K":
        # the same model's maps of the same images, predicted in two runs (MSRA-B1K vs MSRA-B): must agree
        import cv2
        diffs = [np.abs(cv2.imread(str(oof / ds / "Mamba" / f"{i}.png"), 0).astype(int)
                        - cv2.imread(str(half / f"{i}.png"), 0).astype(int)).max() for i in ids]
        print(f"MSRA-B1K maps from the two prediction runs: max abs difference {max(diffs)}, "
              f"images differing {sum(d > 0 for d in diffs)} of {len(ids)}", flush=True)
EOF
$PY scripts/run_sod.py --model samba_halfA --import-dir $IMP --datasets $SETS 2>&1 | tr '\r' '\n' | grep -v "it/s\]" || true
for d in $SETS; do
  n=$(ls $O/$d/sod | wc -l); m=$(ls $IMP/$d | wc -l); echo "$d imported $n of $m"; [ "$n" = "$m" ] || exit 6
done
$PY scripts/run_sam.py --sod-model samba_halfA --prompt mask_zoom --save-probs --datasets $SETS 2>&1 | tr '\r' '\n' | grep -v "it/s\]" || true
for d in $SETS; do
  n=$(ls $O/$d/sod | wc -l); s=$(ls $O/$d/sam_mask_zoom | grep -c "_[123]_p.png$" || true)
  echo "$d sam prob maps $s (expected $((3 * n)))"; [ "$s" = $((3 * n)) ] || exit 7
  [ -s $O/$d/sam_mask_zoom/scores.json ] || { echo "missing scores.json for $d"; exit 7; }
done
echo "HALFPREP16_DONE $(TZ=UTC date +%H:%M) UTC"
