#!/bin/bash
#SBATCH -J sod_obj_deg
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_objdeg_%j.log
# Dec 23: Samba's maps degraded with object-like errors to SelfReformer's F^max on the 3 tuning sets and 5 benchmarks
# (scripts/dec23_degrade_samba.py), written to output/samba_obj/<ds>/sod. CPU only.
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
[ "$SRC" = sam ] && for d in $TUNE $BENCH; do
  t=$(n_ids $d); n=$(ls $SODSAM_OUT/sam_auto_loose/$d | grep -c "\.npz$" || true)
  echo "$d auto masks $n ids $t"
  [ "$n" = "$t" ] || { echo "count mismatch (auto masks)"; exit 5; }
done
echo "SOD=$SOD SRC=$SRC"
[ -e $SODSAM_OUT/$SOD ] && { echo "exists $SODSAM_OUT/$SOD (not overwritten)"; exit 3; }
$PY -I scripts/dec23_degrade_samba.py --workers 30 --source $SRC
for d in $TUNE $BENCH; do
  t=$(n_ids $d); n=$(ls $SODSAM_OUT/$SOD/$d/sod | grep -c "\.png$" || true)
  echo "$SOD $d maps $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
cp results/dec23_degrade_samba/degrade*.json $UP/
echo "OBJDEG_DONE $(TZ=UTC date +%H:%M) UTC"
