#!/bin/bash
#SBATCH -J sod_q3dec
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 5:59:00
#SBATCH -o /u801/oveksler/sodsam/dec20_q3dec_%A_%a.log
# Dec 20 review question 3: does the adapted gain need the SOD map? SAM 2.1's mask decoder fine-tuned on DUTS-TR exactly as
# the paper's DUTS-TR decoder (samba_oof_samft: --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-5, epoch
# chosen on MSOD + MSRA-B1K), but with --image-only: SAM sees the whole image and no mask prompt, so nothing of Samba.
#   --array=0 with SMOKE=1: 48 training images, 1 epoch, ECSSD only (code check)
#   --array=0-2: seeds 0-2, tags samba_q3img_s<seed>, scored on the five benchmarks and SOC-Val, then paired bootstrap
#   against the Samba map (bootstrap_ci.py, as the paper's adapted runs).
source ~/sodsam/code_dec18/jobs/dec20_q/common.sh
S=$SLURM_ARRAY_TASK_ID
echo "job ${SLURM_ARRAY_JOB_ID}_$S host $(hostname) $(TZ=UTC date +%H:%M) UTC smoke ${SMOKE:-0}"
gpu_check
if [ "${SMOKE:-0}" = 1 ]; then
  TAG=samba_q3img_smoke
  $PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-5 --limit 48 \
      --image-only --seed 0 --tag $TAG --test-datasets ECSSD
  $PY -c "import json; r = json.load(open('results/samft/$TAG.json')); assert r['args']['image_only'] is True; print('smoke ok', r['test'])"
  cp results/samft/$TAG.json $UP/
  echo "Q3SMOKE_DONE $(TZ=UTC date +%H:%M) UTC"
  exit 0
fi
TAG=samba_q3img_s$S
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-5 \
    --image-only --seed $S --tag $TAG --max-hours 5.0 --test-datasets $BENCH SOC-Val
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag q3_$TAG --workers 4 && cp results/bootstrap/q3_$TAG.json $UP/ || echo "bootstrap failed (maps kept)"
echo "Q3DEC_DONE $(TZ=UTC date +%H:%M) UTC"
