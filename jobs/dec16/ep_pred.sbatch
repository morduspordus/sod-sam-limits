#!/bin/bash
#SBATCH -J sod_ep16pr
#SBATCH -p VISION -A vision_group --qos=vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec16_eppred_%j.log
# Dec 16 (reviewer M6): maps of one fold-A Samba checkpoint with Samba's test code (test_rgb_sodsam.py, as
# samba_fold.sbatch), into ~/samba/preds_ep/$TAG/<dataset>/Mamba. Env: CK (checkpoint), TAG (e.g. A_ep30),
# SETS (Samba dataset names; MSRA-B covers MSRA-B1K and MSRA-B4K). Then F^max of the maps of each benchmark in SETS
# (all images with a mask, resized to the GT size as score_folds.py).
set -e
[ -n "$CK" ] && [ -n "$TAG" ] && [ -n "$SETS" ] || { echo "set CK, TAG and SETS"; exit 2; }
[ -s "$CK" ] || { echo "missing $CK"; exit 3; }
OUT=~/samba/preds_ep/$TAG
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC: $CK -> $OUT ($SETS)"
nvidia-smi -L
(cd ~/samba/Samba && PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform DATASETS="$SETS" ~/venvs/samba/bin/python -u \
   test/test_rgb_sodsam.py --num_thread 4 --model_path $CK --testsavefold $OUT \
   > ~/samba/ep_pred_${TAG}_$SLURM_JOB_ID.log 2>&1) || { tail -30 ~/samba/ep_pred_${TAG}_$SLURM_JOB_ID.log; exit 4; }
for d in $SETS; do echo "$d maps $(ls $OUT/$d/Mamba | wc -l)"; done
source ~/sodsam/code_dec9/jobs/dec9/common.sh
SETS="$SETS" OUT=$OUT $PY - <<'EOF'
import os
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, ".")
from sodsam import data, metrics
for ds in os.environ["SETS"].split():
    if ds not in data.EVAL_DATASETS:
        continue
    curves = []
    for id_ in data.list_ids(ds):
        pred = data.read_png(Path(os.environ["OUT"]) / ds / "Mamba" / f"{id_}.png")
        gt = data.load_gt(ds, id_)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        curves.append(metrics.f_curve(pred, gt))
    print(f"{ds} map F^max {float(np.mean(curves, axis=0).max()):.4f} ({len(curves)} images)", flush=True)
EOF
echo "EPPRED_DONE $(TZ=UTC date +%H:%M) UTC"
