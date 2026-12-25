#!/bin/bash
#SBATCH -J nonsam448_smk
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec24_nonsam_smoke_%j.log
# Dec 24 (reviews dec24f): smoke of the fairer non-SAM control: the ImageNet Hiera-L (timm) trunk with SAM 2 built at
# 448 px (twice the encoder's 224 training size), decoder/neck/prompt-branch lr 3e-4 (random init), LoRA lr 1e-4.
# 1) 200 images, 1 epoch, test ECSSD; 2) the saved state reloaded with --eval-only must give the same ECSSD F^max;
# 3) the time per training image, to size the full runs.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
HIERA_W=~/sodsam/weights_nonsam/hiera_large_224.mae_in1k_ft_in1k/model.safetensors
NT="--init imagenet_hiera_timm --no-dyn-fallback --hiera-weights $HIERA_W --image-size 448"
T0=$(date +%s)
$PY -I scripts/finetune_sam_decoder.py $NT --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-4 \
    --lora-rank 8 --lora-lr 1e-4 --limit 200 --tag nonsam448_smoke --test-datasets ECSSD
T1=$(date +%s); echo "train+val+test seconds $((T1 - T0))"
cp results/samft/nonsam448_smoke.pt results/samft/nonsam448_smoke_reload.pt
$PY -I scripts/finetune_sam_decoder.py $NT --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 \
    --tag nonsam448_smoke_reload --eval-only --test-datasets ECSSD
$PY -I - <<'PY'
import json
a = json.load(open("results/samft/nonsam448_smoke.json")); b = json.load(open("results/samft/nonsam448_smoke_reload.json"))
fa, fb = a["test"]["ECSSD"]["Fmax"], b["test"]["ECSSD"]["Fmax"]
print("ECSSD", fa, fb); assert abs(fa - fb) < 1e-6
print("RELOAD_OK")
PY
grep -h "epoch\|seconds\|s/it\|time" results/samft/nonsam448_smoke.json | head -5 || true
echo "NONSAM_SMOKE_DONE $(TZ=UTC date +%H:%M) UTC"
