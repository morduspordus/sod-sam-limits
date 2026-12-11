#!/bin/bash
#SBATCH -J sod_ftb4k
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec10_ftb4k_%A_%a.log
# Dec 10 reviews: seeds 1 and 2 of the mask decoder fine-tuned on MSRA-B4K (Table S16, seed 0 = dec9/samft.sbatch,
# 8 epochs at the default lr 3e-5, ~40 min with the bootstrap), for both SOD models. Every job stays under 2 h.
#   task 0/1: samba seeds 1/2, task 2/3: selfreformer seeds 1/2. Tested on the benchmarks + SOC-Val and bootstrapped
#   against the SOD map exactly as samft.sbatch (key x-sod here). SMOKE=1: 48 images, 1 epoch, test ECSSD, _smoke tags.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
T=$SLURM_ARRAY_TASK_ID
SODS=(samba samba selfreformer selfreformer); SOD=${SODS[$T]}
S=$(( T % 2 + 1 ))
TAG=${SOD}_samft_s$S; ARGS="--epochs 8"; TESTS="$BENCH SOC-Val"
if [ "$SMOKE" = 1 ]; then TAG=${TAG}_smoke; ARGS="--epochs 1 --limit 48"; TESTS=ECSSD; fi
echo "T=$T SOD=$SOD TAG=$TAG SEED=$S ARGS=$ARGS TESTS=$TESTS"
$PY scripts/finetune_sam_decoder.py --sod-model $SOD --train-dataset MSRA-B4K $ARGS --seed $S --tag $TAG \
    --max-hours 1.3 --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p $UP/dec10
cp results/samft/$TAG.json $UP/dec10/${TAG}_train.json
cp results/samft/$TAG.json $UP/dec10/
$PY scripts/bootstrap_ci.py --maps sod=$SOD:sod x=$TAG:sod --compare x-sod --datasets $TESTS --tag $TAG --workers 4
cp results/bootstrap/$TAG.json $UP/dec10/${TAG}_boot.json
echo FTB4K_DONE
