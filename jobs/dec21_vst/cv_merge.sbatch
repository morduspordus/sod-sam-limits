#!/bin/bash
#SBATCH -J sod_cvmerge
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 8 --mem=32G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_cvmerge_%j.log
# Dec 21: merge the two test halves of the cross-fitted heads, as jobs/dec9/headcv_nosam_merge.sbatch, for the head with
# SAM's masks of another image (samba_hz_perm_cv, head_perm.sbatch) and, as the reference, the paper's cross-fitted head
# with SAM's masks (samba_hz_cv from samba_hz_cvA/B; its F^max must be Table 5's .940 .970 .868 .900 .957, checked by
# hand from the log). Paired bootstrap: x-sod (null head), c-sod (paper head), c-x. CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
for H in samba_hz_perm_cv samba_hz_cv; do
  [ -e $SODSAM_OUT/$H ] && { echo "exists $H"; exit 4; }
  for d in $BENCH; do
    mkdir -p $SODSAM_OUT/$H/$d/sod
    cp $SODSAM_OUT/${H}A/$d/sod/*.png $SODSAM_OUT/${H}B/$d/sod/*.png $SODSAM_OUT/$H/$d/sod/
    n=$(ls $SODSAM_OUT/$H/$d/sod | grep -c "\.png$" || true); t=$(ls $SODSAM_OUT/samba/$d/sod | grep -c "\.png$" || true)
    echo "$H $d $n sod $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
  done
done
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=samba_hz_perm_cv:sod c=samba_hz_cv:sod --compare x-sod c-sod c-x \
    --datasets $BENCH --tag samba_hz_perm_cv --workers 7
mkdir -p $UP/heads && cp results/bootstrap/samba_hz_perm_cv.json $UP/heads/samba_hz_perm_cv_boot.json
echo "CVMERGE_DONE $(TZ=UTC date +%H:%M) UTC"
