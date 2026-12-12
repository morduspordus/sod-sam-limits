#!/bin/bash
#SBATCH -J sod_halfprep
#SBATCH --nice=100
# Partition and GPU on the command line: VISION and ALL twins (twin.sh).
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec12_halfprep_%j.log
# Dec 11 reviews (TPAMI W4/Q3, IJCV W5/Q5): does the MSRA-B4K decoder gain like the out-of-fold DUTS-TR decoder when
# it is trained on the maps of the two half-DUTS-TR Samba models (fold A/B, epoch 50, the models behind samba_oof)?
# Stage 1: their maps of MSRA-B (5000 images, a superset of MSRA-B4K), merged into one map per MSRA-B4K image
# (sorted ids, even positions from fold A, odd from fold B, so each image has the map of a model that did not see
# it and the two models contribute equally), imported as the SOD model "samba_half" (every other dataset links to
# the released Samba's maps, as for samba_oof), SAM's zoom-in prompt on them, and F^max of both map sets on MSRA-B4K.
# Stage 2: half_samft.sbatch (decoders), half_eval.sbatch (outline at 1/2).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
source ~/sodsam/code_dec9/jobs/dec12/twin.sh
twin_lock
gpu_check
echo "job $SLURM_JOB_ID host $(hostname) $(date +%H:%M)"
CK=~/samba/Samba/checkpoints/oof
for F in A B; do
  [ -s $CK/samba_${F}_ep50.pth ] || { echo "missing $CK/samba_${F}_ep50.pth"; exit 3; }
  OUTF=~/samba/preds_half/fold$F
  n=$(ls $OUTF/MSRA-B/Mamba 2>/dev/null | wc -l)
  if [ "$n" -lt 5000 ]; then
    (cd ~/samba/Samba && PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform DATASETS="MSRA-B" ~/venvs/samba/bin/python -u \
       test/test_rgb_sodsam.py --num_thread 4 --model_path $CK/samba_${F}_ep50.pth --testsavefold $OUTF \
       > ~/samba/half_pred_${F}_$SLURM_JOB_ID.log 2>&1) || { tail -30 ~/samba/half_pred_${F}_$SLURM_JOB_ID.log; exit 4; }
  fi
  n=$(ls $OUTF/MSRA-B/Mamba | wc -l); echo "fold $F MSRA-B maps $n"; [ "$n" = 5000 ] || exit 5
done
$PY - <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from sodsam import data
ids = data.list_ids("MSRA-B4K")
root = Path.home() / "samba" / "preds_half"
dst = root / "merged" / "MSRA-B4K"
dst.mkdir(parents=True, exist_ok=True)
count = {"A": 0, "B": 0}
for i, id_ in enumerate(ids):
    f = "A" if i % 2 == 0 else "B"
    src = root / f"fold{f}" / "MSRA-B" / "Mamba" / f"{id_}.png"
    assert src.exists(), src
    lnk = dst / f"{id_}.png"
    if lnk.is_symlink() or lnk.exists():
        lnk.unlink()
    lnk.symlink_to(src)
    count[f] += 1
print("merged", len(ids), count)
assert len(ids) == 3950, len(ids)
EOF
O=$SODSAM_OUT/samba_half; mkdir -p $O
for d in MSOD MSRA-B1K DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS SOC-Val; do
  [ -e $O/$d ] || ln -s $SODSAM_OUT/samba/$d $O/$d
done
$PY scripts/run_sod.py --model samba_half --import-dir ~/samba/preds_half/merged --datasets MSRA-B4K
n=$(ls $O/MSRA-B4K/sod | wc -l); echo "imported $n"; [ "$n" = 3950 ] || exit 6
$PY scripts/run_sam.py --sod-model samba_half --prompt mask_zoom --save-probs --datasets MSRA-B4K
echo "sam $(ls $O/MSRA-B4K/sam_mask_zoom | wc -l)"
mkdir -p ~/sodsam/up/dec12
$PY -I scripts/score_maps.py --model samba_half --datasets MSRA-B4K --workers 6 --out ~/sodsam/up/dec12/score_samba_half_b4k.json
$PY -I scripts/score_maps.py --model samba --datasets MSRA-B4K --workers 6 --out ~/sodsam/up/dec12/score_samba_b4k.json
echo "HALFPREP_DONE $(date +%H:%M)"
