#!/bin/bash
#SBATCH -J dose_seedchk
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 4 --mem=8G -t 0:30:00
#SBATCH -o /u801/oveksler/sodsam/dec24_seedcheck_%j.log
# Dec 24: check of scripts/dec24_dose_seed.py's assumption. samba_obj (Dec 23) ran SAM on every image; on its CLEAN
# images (sod png hard-linked to Samba's) its masks should equal Samba's stored masks. Mean IoU and exact-equality share.
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I - <<'PY'
import os, sys
sys.path.insert(0, ".")
import numpy as np
from sodsam import data
for ds in ["DUTS-TE", "PASCAL-S", "MSRA-B1K"]:
    a, b = data.run_dir("samba", ds, "sod"), data.run_dir("samba_obj", ds, "sod")
    sa, sb = data.run_dir("samba", ds, "sam_mask_zoom"), data.run_dir("samba_obj", ds, "sam_mask_zoom")
    ious, eq, n = [], 0, 0
    for i in data.list_ids(ds)[:400]:
        if os.stat(a / f"{i}.png").st_ino != os.stat(b / f"{i}.png").st_ino:
            continue
        n += 1
        for k in (1, 2, 3):
            x, y = data.read_png(sa / f"{i}_{k}.png") > 0, data.read_png(sb / f"{i}_{k}.png") > 0
            ious.append((x & y).sum() / max((x | y).sum(), 1)); eq += int(np.array_equal(x, y))
    print(ds, "clean images", n, "masks", len(ious), "mean IoU %.4f" % np.mean(ious), "min %.4f" % np.min(ious), "identical %.3f" % (eq / len(ious)), flush=True)
PY
echo SEEDCHECK_DONE
