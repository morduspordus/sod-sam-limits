#!/bin/bash
#SBATCH -J sod_ftseed
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec10_ftseed_%A_%a.log
# Dec 10 reviews: seeds 1 and 2 of the two adaptation runs that are now headline numbers (seed 0 = the runs in
# Tables S16 / S17). Every job stays under 2 h (no big-job slot).
#   tasks 0/1: LoRA (rank 8) + decoder on MSRA-B4K for Samba, seeds 1/2, exactly as samft2.sbatch task 2
#              (8 epochs, lr 3e-5, LoRA lr 1e-4, --max-hours 1.45), tested and bootstrapped here (seed 0 took ~1.4 h)
#   tasks 2/3: decoder on out-of-fold DUTS-TR maps, seeds 1/2, exactly as oof_train.sbatch task 3 (8 epochs,
#              --max-hours 1.4), but tested only on MSOD here; the benchmarks follow in samft_seeds_eval.sbatch
# SMOKE=1: 48 images, 1 epoch, test ECSSD, tags with _smoke.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
T=$SLURM_ARRAY_TASK_ID
S=$(( T % 2 + 1 ))
if [ $T -le 1 ]; then
  SOD=samba; TAG=samba_samft_lora_s$S; TRAIN=MSRA-B4K; MAXH=1.45
  ARGS="--epochs 8 --lr 3e-5 --lora-rank 8 --lora-lr 1e-4"; TESTS="$BENCH SOC-Val"
else
  SOD=samba_oof; TAG=samba_oof_samft_s$S; TRAIN=DUTS-TR; MAXH=1.4
  ARGS="--epochs 8"; TESTS="MSOD"
fi
if [ "$SMOKE" = 1 ]; then TAG=${TAG}_smoke; ARGS="$ARGS --epochs 1 --limit 48"; TESTS=ECSSD; fi
echo "T=$T SOD=$SOD TAG=$TAG SEED=$S TRAIN=$TRAIN ARGS=$ARGS TESTS=$TESTS"
$PY scripts/finetune_sam_decoder.py --sod-model $SOD --train-dataset $TRAIN $ARGS --seed $S --tag $TAG \
    --max-hours $MAXH --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p $UP/dec10
cp results/samft/$TAG.json $UP/dec10/${TAG}_train.json
if [ $T -le 1 ] && [ "$SMOKE" != 1 ]; then
  $PY scripts/bootstrap_ci.py --maps sod=$SOD:sod x=$TAG:sod --compare x-sod --datasets $TESTS --tag $TAG --workers 4
  cp results/samft/$TAG.json $UP/dec10/
  cp results/bootstrap/$TAG.json $UP/dec10/${TAG}_boot.json
fi
echo FTSEED_DONE
