#!/bin/bash
#SBATCH -J sod_a16head
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_head_%A_%a.log
# Dec 16 review: the fusion head + SAM's frozen image embedding (Table S-sam-embed: --sam-embed, zoom-in prompt,
# 30 epochs) trained on the out-of-fold Samba maps of DUTS-TR exactly as the head of Table S-oof
# (oof_train.sbatch tasks 0-2), selected on MSOD + MSRA-B1K, applied to the released Samba's maps of the benchmarks +
# SOC-Val (test embeddings computed live), paired bootstrap against the Samba map. One task per seed (--array=S).
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
gpu_check
S=$SLURM_ARRAY_TASK_ID
TAG=samba_hz_oof_emb_s$S
$PY scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 5 --train-dataset DUTS-TR \
    --seed $S --sam-embed --embed-live --tag $TAG --test-datasets $BENCH SOC-Val
cp results/head/$TAG.json $UP2/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP2/${TAG}_boot.json
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo HEAD_DONE
