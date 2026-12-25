#!/bin/bash
#SBATCH -J fresh_dec
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 9:00:00
#SBATCH -o /u801/oveksler/sodsam/dec25_fresh_dec_%A_%a.log
# Dec 25 (review dec25b r3 M3): SAM 2.1's pretrained image encoder with LoRA and a re-initialized mask decoder
# (finetune_sam_decoder.py --init sam_fresh_decoder), else the LoRA recipe of jobs/dec16_adapt/lora.sbatch with the decoder
# learning rate of the parts that start at random raised tenfold (3e-4) as in the 448 px non-SAM control. Task 9: smoke
# (200 images, 1 epoch, reload must give the same F^max). Tasks 0-2: seeds, all eight epochs (--max-hours is a guard).
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
source ~/sodsam/code_dec18/jobs/dec25_twin.sh
twin_lock
T=$SLURM_ARRAY_TASK_ID
RUN="$PY scripts/dec24_thur_run.py"
FD="--init sam_fresh_decoder --no-dyn-fallback --lora-rank 8 --lora-lr 1e-4"
if [ $T = 9 ]; then
  $PY -I scripts/finetune_sam_decoder.py $FD --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-4 --limit 200 \
      --tag freshdec_smoke --test-datasets ECSSD
  cp results/samft/freshdec_smoke.pt results/samft/freshdec_smoke_reload.pt
  $PY -I scripts/finetune_sam_decoder.py $FD --sod-model samba_oof --train-dataset DUTS-TR --tag freshdec_smoke_reload \
      --eval-only --test-datasets ECSSD
  $PY -I -c "import json; a=json.load(open('results/samft/freshdec_smoke.json'))['test']['ECSSD']['Fmax']; b=json.load(open('results/samft/freshdec_smoke_reload.json'))['test']['ECSSD']['Fmax']; print(a, b); assert abs(a-b) < 1e-6; print('RELOAD_OK')"
  echo "FRESH_SMOKE_DONE $(TZ=UTC date +%H:%M) UTC"; exit 0
fi
$PY -I -c "import json; a=json.load(open('results/samft/freshdec_smoke.json'))['test']['ECSSD']['Fmax']; b=json.load(open('results/samft/freshdec_smoke_reload.json'))['test']['ECSSD']['Fmax']; assert abs(a-b) < 1e-6, (a, b); print('smoke reload ok', a, b)"
S=$T; TAG=samba_oof_freshdec_lora_s$S
$RUN scripts/finetune_sam_decoder.py $FD --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-4 --seed $S \
    --tag $TAG --max-hours 7.0 --test-datasets $BENCH SOC-Val HRSOD-TE-1k UHRSD-TE-1k THUR15K MSOD MSRA-B1K
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP/
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/${TAG}_boot.json
echo "FRESH_DEC_DONE $(TZ=UTC date +%H:%M) UTC"
