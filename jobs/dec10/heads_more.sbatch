#!/bin/bash
#SBATCH -J sod_hmore
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH --array=0-6
#SBATCH -o /u801/oveksler/sodsam/dec10_hmore_%A_%a.log
# Dec 10 reviews (TVC W4, TPAMI W4): more fusion heads, with exactly the arguments recorded in the existing head
# JSONs (epochs 30, batch 16, size 352, lr 1e-3, workers 5, MSRA-B4K, selection on MSOD + MSRA-B1K, inputs rgb sod sam).
#   task 0: SelfReformer, plain prompt (mask_soft), seed 2 = third seed of selfreformer_hsoft_s0/_s1 (benchmarks only, as those)
#   tasks 1-3: VSCode-S, zoom-in prompt (mask_zoom), seeds 0/1/2      tasks 4-6: VST++-B, the same
#   seed 0 of each new model: paired bootstrap against its SOD map on the benchmarks.
# SMOKE=1: 32 training images, 1 epoch, test ECSSD, _smoke tags.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
T=$SLURM_ARRAY_TASK_ID
if [ $T -eq 0 ]; then
  SOD=selfreformer; PROMPT=mask_soft; S=2; TAG=selfreformer_hsoft_s2
else
  SODS=(x vscode vscode vscode vstpp vstpp vstpp); SOD=${SODS[$T]}; PROMPT=mask_zoom; S=$(( (T - 1) % 3 )); TAG=${SOD}_hz_s$S
fi
EXTRA=""; TESTS="$BENCH"
if [ "$SMOKE" = 1 ]; then TAG=${TAG}_smoke; EXTRA="--max-train 32 --epochs 1"; TESTS=ECSSD; fi
echo "T=$T SOD=$SOD PROMPT=$PROMPT SEED=$S TAG=$TAG TESTS=$TESTS EXTRA=$EXTRA"
$PY scripts/train_head.py --sod-model $SOD --prompt $PROMPT --epochs 30 --workers 5 --train-dataset MSRA-B4K \
    --seed $S --tag $TAG --test-datasets $TESTS $EXTRA
mkdir -p $UP/dec10/heads
cp results/head/$TAG.json $UP/dec10/heads/
if [ $T -ne 0 ] && [ $S -eq 0 ]; then
  $PY scripts/bootstrap_ci.py --maps sod=$SOD:sod x=$TAG:sod --compare x-sod --datasets $TESTS --tag $TAG --workers 4
  cp results/bootstrap/$TAG.json $UP/dec10/heads/${TAG}_boot.json
fi
echo HMORE_DONE
