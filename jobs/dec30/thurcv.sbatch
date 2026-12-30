#!/bin/bash
#SBATCH -J d30_thur
#SBATCH -c 4 --mem=24G -t 4:30:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec30_thur_%A_%a.log
# Dec 30 (CVIU review dec30a, r06/r09/r10: is the DUTS-TR room the DUTS group's labeling?): the adapted SAMs of the
# paper, trained on one half of THUR15K (a group unrelated to DUTS, honest released-Samba maps) instead of DUTS-TR, and
# tested on the other half, the five benchmarks, HRSOD-TE and UHRSD-TE. Recipes unchanged from the DUTS-TR runs:
#   dec   the mask decoder, 8 epochs, lr 3e-5                              (jobs/dec10 samft_seeds, Table S-oof)
#   lora  the mask decoder + LoRA rank 8 (alpha 16) on the encoder's qkv, LoRA lr 1e-4  (jobs/dec16_adapt/lora.sbatch)
# Selection (epoch) on MSOD + MSRA-B1K as always; maps of MSOD + MSRA-B1K are written for the validation thresholds.
# Tasks 0-11: fold = A/B (T % 2), method = dec/lora ((T / 2) % 2), seed = T / 4. Train THUR15K-<fold>, test the other.
# SMOKE=1: lora on 48 images, 1 epoch, test ECSSD + the other half, then a reload check of the saved state on ECSSD.
# Partition, account, GPU and throttle are given at sbatch. Analysis: scripts/dec30_thurcv_eval.py.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
case "$(hostname)" in watgpu1008*|watgpu1109*) PY=~/venvs/sam2_bw/bin/python ;; esac
RUN="$PY scripts/dec30_thur_cv.py"
echo "python $PY"
$PY -I -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 4
if [ "${SMOKE:-0}" = 1 ]; then $RUN check --link samba; else $RUN check; fi
T=${SLURM_ARRAY_TASK_ID:-0}
FOLDS=(A B); F=${FOLDS[$((T % 2))]}; O=${FOLDS[$(((T + 1) % 2))]}
if [ $(((T / 2) % 2)) = 0 ]; then M=dec; ARGS=""; else M=lora; ARGS="--lora-rank 8 --lora-lr 1e-4"; fi
S=$((T / 4))
TAG=samba_thur${F}_${M}_s$S
TESTS="THUR15K-$O $BENCH HRSOD-TE-1k UHRSD-TE-1k $VAL"
EP=8; LIM=""
if [ "${SMOKE:-0}" = 1 ]; then TAG=samba_thur${F}_lora_smoke; M=lora; ARGS="--lora-rank 8 --lora-lr 1e-4"; EP=1; LIM="--limit 48"
  TESTS="ECSSD THUR15K-$O"; fi
echo "task $T fold $F (test $O) method $M seed $S tag $TAG tests $TESTS"
$RUN scripts/finetune_sam_decoder.py --sod-model samba --train-dataset THUR15K-$F --epochs $EP --lr 3e-5 $ARGS $LIM \
    --seed $S --tag $TAG --max-hours 3.3 --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
if [ "${SMOKE:-0}" = 1 ]; then
  cp results/samft/$TAG.pt results/samft/${TAG}_reload.pt
  $RUN scripts/finetune_sam_decoder.py --sod-model samba --train-dataset THUR15K-$F --lr 3e-5 $ARGS --seed $S \
      --tag ${TAG}_reload --eval-only --test-datasets ECSSD
  $PY -I -c "import json; a=json.load(open('results/samft/$TAG.json'))['test']['ECSSD']['Fmax']; b=json.load(open('results/samft/${TAG}_reload.json'))['test']['ECSSD']['Fmax']; assert abs(a-b) < 1e-6, (a, b); print('smoke reload ok', a, b)"
fi
mkdir -p ~/sodsam/up/dec30
cp results/samft/$TAG.json ~/sodsam/up/dec30/
echo "THUR_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
