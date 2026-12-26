#!/bin/bash
#SBATCH -J d26_nomask
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 3:00:00
#SBATCH -a 0-5
#SBATCH -o /u801/oveksler/sodsam/dec26_nomask_%A_%a.log
# Dec 26 (review dec26 r3 M4 (i), r1 M6): the DUTS-TR head without SAM's masks and probabilities (--inputs rgb sod) but
# with a strong image embedding, so that a learner with a strong feature and no SAM masks is trained on exactly the head's
# data (out-of-fold maps, 30 epochs, selection on MSOD + MSRA-B1K, whose maps are written too). Tasks 0-2: DINOv2's
# embedding (samba_hz_oof_dinonm_s<seed>), tasks 3-5: SAM's embedding (samba_hz_oof_embnm_s<seed>); the head with
# neither is samba_hz_oof_nosam_s<seed> (Dec 16). Test sets: the benchmarks, SOC-Val and the held-out sets.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
twin_lock
T=$SLURM_ARRAY_TASK_ID; S=$((T % 3))
if [ $T -lt 3 ]; then TAG=samba_hz_oof_dinonm_s$S; SRC="--embed-source dinov2"; else TAG=samba_hz_oof_embnm_s$S; SRC=""; fi
$RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 5 --train-dataset DUTS-TR \
    --seed $S --inputs rgb sod --sam-embed --embed-live $SRC --tag $TAG --test-datasets $BENCH SOC-Val $HELD
cp results/head/$TAG.json $UP/
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/${TAG}_boot.json
echo "NOMASK_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
