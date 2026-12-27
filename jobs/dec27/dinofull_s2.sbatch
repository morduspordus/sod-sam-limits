#!/bin/bash
#SBATCH -J d27_dinofull_s2
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --nodelist=watgpu208
#SBATCH -c 4 --mem=48G -t 8:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_dinofull_s2_%j.log
# Dec 27 (user request): seed 2 of jobs/dec27/dinofull.sbatch as a separate job, to finish sooner. It must run on
# watgpu208, where job 1855974 built the full DINOv2 cache on local disk. The cache is hard-linked (cp -al, no extra
# space) into this job's own directory, so it survives whichever job ends first, and only that directory is removed at
# exit. Distinct tag samba_hz_oof_dinofull_s2sep, so nothing collides with job 1855974's own seed 2 if it starts it.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
SRC=/tmp/oveksler_dinofull_1855974
export DINOV2_FULL_DIR=/tmp/oveksler_dinofull_s2_${SLURM_JOB_ID}
case "$DINOV2_FULL_DIR" in /tmp/oveksler_dinofull_s2_[0-9]*) ;; *) echo "bad cache dir $DINOV2_FULL_DIR"; exit 2 ;; esac
[ -d "$SRC" ] || { echo "no source cache $SRC"; exit 3; }
[ -e "$DINOV2_FULL_DIR" ] && { echo "exists $DINOV2_FULL_DIR"; exit 2; }
trap 'case "$DINOV2_FULL_DIR" in /tmp/oveksler_dinofull_s2_[0-9]*) rm -rf "$DINOV2_FULL_DIR" ;; esac' EXIT
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date '+%m-%d %H:%M') UTC"
cp -al "$SRC" "$DINOV2_FULL_DIR"
for d in DUTS-TR MSOD MSRA-B1K; do
  a=$(ls "$SRC/$d" | wc -l); b=$(ls "$DINOV2_FULL_DIR/$d" | wc -l)
  echo "$d $a $b"; [ "$a" -eq "$b" ] && [ "$a" -gt 0 ] || { echo "link count mismatch $d"; exit 4; }
done
TAG=samba_hz_oof_dinofull_s2sep
$RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 3 --train-dataset DUTS-TR \
    --seed 2 --inputs rgb sod --sam-embed --embed-live --embed-source dinov2full --tag $TAG \
    --test-datasets $BENCH SOC-Val $HELD
cp results/head/$TAG.json $UP/
echo "DINOFULL_S2SEP_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
