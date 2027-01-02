#!/bin/bash
#SBATCH -J j01_vres
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1209,watgpu1008,watgpu1109
#SBATCH -c 6 --mem=40G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/jan01_vres_%A_%a.log
# Jan 1 (CVIU review dec30b r01 M1): the learned frozen-SAM probe that cannot fall below the vote. The paper's first
# head (MSRA-B4K, mask_zoom, 30 epochs, lr 1e-3, selection on MSOD + MSRA-B1K) with --vote-residual: the vote's map as a
# ninth input and the output = the vote + a gated correction that starts at 0, epoch -1 (the vote) in the selection.
# Tested on the five benchmarks, the held-out sets and the selection sets. Three seeds (tasks 0-2).
# Task 0 first reruns the paper's head (ckpt samba_hz.pt, --eval-only) on MSOD + MSRA-B1K and compares its maps with
# the stored samba_hz_tune maps (regression check of the edited train_head.py on the default path).
# SMOKE=1: 64 training images, 1 epoch, test ECSSD.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
$PY -I -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 4
for d in MSOD MSRA-B1K MSRA-B4K $BENCH $HELD; do
  n=$(ls $SODSAM_OUT/samba/$d/gc_zoom 2>/dev/null | wc -l); m=$(n_ids $d)
  [ "$n" -ge "$m" ] || { echo "vote maps missing: samba $d gc_zoom $n of $m"; exit 3; }
done
T=${SLURM_ARRAY_TASK_ID:-0}
if [ "$T" = 0 ] && [ "${SMOKE:-0}" != 1 ]; then
  R=samba_hz_regr_jan01
  $RUN scripts/train_head.py --sod-model samba --prompt mask_zoom --eval-only ~/sodsam/code_dec9/ckpt/samba_hz.pt \
      --val-datasets MSOD --test-datasets MSRA-B1K --tag $R
  $PY -I - $SODSAM_OUT/$R $SODSAM_OUT/samba_hz_tune <<'EOF'
import sys, os
import numpy as np
from PIL import Image
new, ref = sys.argv[1:3]
tot = same = 0
worst = (0, 0.0, None)
for ds in ("MSOD", "MSRA-B1K"):
    fs = sorted(os.listdir(os.path.join(ref, ds, "sod")))
    assert sorted(os.listdir(os.path.join(new, ds, "sod"))) == fs, ds
    for f in fs:
        a = np.asarray(Image.open(os.path.join(new, ds, "sod", f))).astype(int)
        b = np.asarray(Image.open(os.path.join(ref, ds, "sod", f))).astype(int)
        d = np.abs(a - b)
        tot += 1
        same += int(d.max() == 0)
        if (d.max(), (d > 0).mean()) > worst[:2]:
            worst = (int(d.max()), float((d > 0).mean()), f)
print(f"REGRESSION {same} of {tot} maps identical; worst max diff {worst[0]} on {worst[1]:.5f} of pixels ({worst[2]})")
assert worst[0] <= 1 and worst[1] < 1e-3, "default head path changed"
print("REGRESSION_OK")
EOF
fi
TAG=samba_hzvres_s$T; EP=30; LIM=""; TESTS="$BENCH $HELD"
if [ "${SMOKE:-0}" = 1 ]; then TAG=samba_hzvres_smoke; EP=1; LIM="--max-train 64"; TESTS=ECSSD; fi
[ -e results/head/$TAG.pt ] && [ "${SMOKE:-0}" != 1 ] && { echo "exists results/head/$TAG.pt"; exit 4; }
echo "task $T tag $TAG epochs $EP tests $TESTS"
$RUN scripts/train_head.py --sod-model samba --prompt mask_zoom --train-dataset MSRA-B4K --epochs $EP --workers 5 \
    --seed $T --vote-residual --tag $TAG $LIM --test-datasets $TESTS
[ -s results/head/$TAG.pt ] || { echo "missing results/head/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/jan01; cp results/head/$TAG.json ~/sodsam/up/jan01/
echo "VRES_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
