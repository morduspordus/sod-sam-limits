#!/bin/bash
#SBATCH -J dino_head
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -a 0-2
#SBATCH -o /u801/oveksler/sodsam/dec25_dino_head_%A_%a.log
# Dec 25: the DUTS-TR head with DINOv2's embedding in place of SAM's (otherwise exactly jobs/dec16_adapt/head.sbatch:
# out-of-fold maps, zoom-in prompt with SAM's masks, 30 epochs, selection on MSOD + MSRA-B1K), one task per seed; test sets
# the benchmarks, SOC-Val, the held-out sets, and the validation sets (for their thresholds); paired bootstrap against Samba.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
source ~/sodsam/code_dec18/jobs/dec25_twin.sh
twin_lock
S=$SLURM_ARRAY_TASK_ID
TAG=samba_hz_oof_dino_s$S
RUN="$PY scripts/dec24_thur_run.py"
$RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 5 --train-dataset DUTS-TR \
    --seed $S --sam-embed --embed-live --embed-source dinov2 --tag $TAG \
    --test-datasets $BENCH SOC-Val HRSOD-TE-1k UHRSD-TE-1k THUR15K MSOD MSRA-B1K
cp results/head/$TAG.json $UP/
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/${TAG}_boot.json
echo "DINO_HEAD_DONE $(TZ=UTC date +%H:%M) UTC"
