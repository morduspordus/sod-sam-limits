#!/bin/bash
#SBATCH -J dose_deg
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_dosedeg_%j.log
# Dec 24 (review dec24e M5): the dose-response levels 0.5, 1.5, 2.0, 2.5 of the Samba-to-SelfReformer gap
# (scripts/dec24_dose_degrade.py) for one source (SRC=sam|color). CPU only.
set -e
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SRC=$SRC"
$PY -I scripts/dec24_dose_degrade.py --workers 30 --source $SRC --frac 0.5 1.5 2.0 2.5
B=$([ "$SRC" = sam ] && echo samba_obj || echo samba_col)
for f in 050 150 200 250; do for d in $TUNE $BENCH; do
  t=$(n_ids $d); n=$(ls $SODSAM_OUT/${B}_f$f/$d/sod | grep -c "\.png$" || true)
  echo "${B}_f$f $d maps $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done; done
mkdir -p ~/sodsam/up/dec24_dose && cp results/dec24_dose/degrade_*.json ~/sodsam/up/dec24_dose/
echo "DOSEDEG_DONE $(TZ=UTC date +%H:%M) UTC"
