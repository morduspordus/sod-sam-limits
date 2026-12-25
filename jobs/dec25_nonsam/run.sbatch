#!/bin/bash
#SBATCH -J nonsam448
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 9:00:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec25_nonsam448_%A_%a.log
# Dec 25 (reviews dec24f): the fairer non-SAM control. The LoRA + decoder recipe of jobs/dec16_adapt/lora.sbatch
# (rank 8, LoRA lr 1e-4, 8 epochs, out-of-fold DUTS-TR Samba maps, selection on MSOD + MSRA-B1K, applied to the
# released Samba's maps) with the ImageNet Hiera-L (timm) trunk and SAM 2 built at 448 px, the decoder, neck and
# prompt branch (random init) at lr 3e-4. Smoke: jobs/dec24_nonsam/smoke.sbatch (reload exact). --max-hours is a guard
# so that the test evaluation fits in the job. One task per seed.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
S=$SLURM_ARRAY_TASK_ID
TAG=nonsam448_lora_s$S
HIERA_W=~/sodsam/weights_nonsam/hiera_large_224.mae_in1k_ft_in1k/model.safetensors
[ -s $HIERA_W ] || { echo "missing $HIERA_W"; exit 3; }
NT="--init imagenet_hiera_timm --no-dyn-fallback --hiera-weights $HIERA_W --image-size 448"
$PY -I scripts/finetune_sam_decoder.py $NT --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-4 \
    --lora-rank 8 --lora-lr 1e-4 --seed $S --tag $TAG --max-hours 7.0 --test-datasets $BENCH SOC-Val
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP/
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/${TAG}_boot.json
echo "NONSAM448_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
