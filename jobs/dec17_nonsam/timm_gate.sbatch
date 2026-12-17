#!/bin/bash
#SBATCH -J sod_n17tg
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:30:00
#SBATCH -o /u801/oveksler/sodsam/dec17n_tgate_%j.log
# Dec 17 review, faithful non-SAM control (timm_run.sbatch depends on this job), before any training:
#  (a) fidelity gate of the ImageNet Hiera-L run in its own timm code as SAM 2's trunk (scripts/nonsam_timm_gate.py):
#      at 224 on 1024 DUTS-TR images (labels unused) top-1 agreement >= 0.99 and stage-4 cosine >= 0.999 with the
#      original timm model; at 1024 resampled position embedding, stage widths/strides and FPN shapes as SAM 2.1's
#  (b) smoke of --init imagenet_hiera_timm: 48 images, 1 epoch, test ECSSD; the saved state reloaded with --eval-only
#      gives the same ECSSD F^max
source ~/sodsam/code_dec9/jobs/dec17_nonsam/common.sh
gpu_check
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
$PY scripts/nonsam_timm_gate.py --weights $HIERA_W --images 1024 --out results/nonsam/timm_gate.json
cp results/nonsam/timm_gate.json $UP3/
NT="--init imagenet_hiera_timm --no-dyn-fallback --hiera-weights $HIERA_W"
$PY scripts/finetune_sam_decoder.py $NT --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-5 \
    --lora-rank 8 --lora-lr 1e-4 --limit 48 --tag nonsam_timm_lora_smoke --test-datasets ECSSD
cp results/samft/nonsam_timm_lora_smoke.pt results/samft/nonsam_timm_lora_smoke_reload.pt
$PY scripts/finetune_sam_decoder.py $NT --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 \
    --tag nonsam_timm_lora_smoke_reload --eval-only --test-datasets ECSSD
$PY scripts/dec16_adapt.py check-f results/samft/nonsam_timm_lora_smoke_reload.json \
    results/samft/nonsam_timm_lora_smoke.json ECSSD --tol 1e-6
cp results/samft/nonsam_timm_lora_smoke.json results/samft/nonsam_timm_lora_smoke_reload.json $UP3/
nvidia-smi --query-gpu=memory.used --format=csv
df -h ~ | tail -1
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo TGATE_DONE
