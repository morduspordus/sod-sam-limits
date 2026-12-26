#!/bin/bash
#SBATCH -J d26_dlora
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 10:00:00
#SBATCH -o /u801/oveksler/sodsam/dec26_dlora_%A_%a.log
# Dec 26 (review dec26 r3 M4 (ii)): DINOv2 ViT-L/14 with LoRA in place of SAM's image encoder (finetune_sam_decoder.py
# --init dinov2_lora, sodsam/dinov2_trunk.py), else the recipe of the ImageNet control (jobs/dec25_nonsam/run.sbatch):
# rank 8, LoRA lr 1e-4, the random parts (pyramid, neck, prompt branch, decoder) at 3e-4, 8 epochs, out-of-fold DUTS-TR
# Samba maps, selection on MSOD + MSRA-B1K, applied to the released Samba's maps. Task 9: smoke (200 images, 1 epoch,
# reload must give the same F^max). Tasks 0-2: seeds (--max-hours is a guard so that the test evaluation fits).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
twin_lock
T=$SLURM_ARRAY_TASK_ID
DL="--init dinov2_lora --no-dyn-fallback --lora-rank 8 --lora-lr 1e-4"
if [ $T = 9 ]; then
  $PY -I scripts/finetune_sam_decoder.py $DL --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-4 --limit 200 \
      --tag dlora_smoke --test-datasets ECSSD
  cp results/samft/dlora_smoke.pt results/samft/dlora_smoke_reload.pt
  $PY -I scripts/finetune_sam_decoder.py $DL --sod-model samba_oof --train-dataset DUTS-TR --tag dlora_smoke_reload \
      --eval-only --test-datasets ECSSD
  $PY -I -c "import json; a=json.load(open('results/samft/dlora_smoke.json')); b=json.load(open('results/samft/dlora_smoke_reload.json')); fa, fb = a['test']['ECSSD']['Fmax'], b['test']['ECSSD']['Fmax']; print(fa, fb, a['log'][-1].get('seconds')); assert abs(fa-fb) < 1e-6; print('RELOAD_OK')"
  cp results/samft/dlora_smoke.json $UP/
  echo "DLORA_SMOKE_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"; exit 0
fi
$PY -I -c "import json; a=json.load(open('results/samft/dlora_smoke.json'))['test']['ECSSD']['Fmax']; b=json.load(open('results/samft/dlora_smoke_reload.json'))['test']['ECSSD']['Fmax']; assert abs(a-b) < 1e-6, (a, b); print('smoke reload ok', a, b)"
S=$T; TAG=samba_oof_dlora_s$S
$RUN scripts/finetune_sam_decoder.py $DL --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-4 --seed $S \
    --tag $TAG --max-hours 7.5 --test-datasets $BENCH SOC-Val $HELD $VAL
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP/
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/${TAG}_boot.json
echo "DLORA_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
