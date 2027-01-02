#!/bin/bash
#SBATCH -J j01_rlora
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1209,watgpu1008,watgpu1109
#SBATCH -c 6 --mem=40G -t 9:00:00
#SBATCH -o /u801/oveksler/sodsam/jan01_rlora_%A_%a.log
# Jan 1 (CVIU review dec30b r01 M5: the SAM-free learned controls end below the map they refine, so "the room needs
# SAM" is under-tested). The adapted networks with --residual (finetune_sam_decoder.py): output = the Samba map's logit
# + a gate (starting at 0) times the network's output, so every network starts as the map and epoch -1 competes in the
# selection. Matched pair, both on the out-of-fold Samba maps of DUTS-TR, selection on MSOD + MSRA-B1K:
#   tasks 0-2  lres  SAM 2.1 + LoRA, the paper's recipe (jobs/dec16_adapt/lora.sbatch), seed = task
#   tasks 3-5  nres  the ImageNet Hiera-L control at 448 px, the recipe of jobs/dec25_nonsam/run.sbatch, seed = task - 3
# Both with --no-dyn-fallback (one output token). Tested on the benchmarks, the held-out sets and MSOD + MSRA-B1K (whose
# maps give the validation thresholds). SMOKE=1: 48 images, 1 epoch, test ECSSD.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
$PY -I -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 4
T=${SLURM_ARRAY_TASK_ID:-0}
HIERA_W=~/sodsam/weights_nonsam/hiera_large_224.mae_in1k_ft_in1k/model.safetensors
if [ "$T" -lt 3 ]; then
  S=$T; TAG=samba_oof_lres_s$S
  ARGS="--lr 3e-5"
else
  S=$((T - 3)); TAG=nonsam448_res_s$S
  [ -s $HIERA_W ] || { echo "missing $HIERA_W"; exit 3; }
  ARGS="--init imagenet_hiera_timm --hiera-weights $HIERA_W --image-size 448 --lr 3e-4"
fi
EP=8; LIM=""; TESTS="$BENCH $HELD $VAL"
if [ "${SMOKE:-0}" = 1 ]; then TAG=${TAG}_smoke; EP=1; LIM="--limit 48"; TESTS=ECSSD; fi
[ -e results/samft/$TAG.pt ] && [ "${SMOKE:-0}" != 1 ] && { echo "exists results/samft/$TAG.pt"; exit 4; }
echo "task $T seed $S tag $TAG args $ARGS tests $TESTS"
$RUN scripts/finetune_sam_decoder.py $ARGS --no-dyn-fallback --residual --sod-model samba_oof --train-dataset DUTS-TR \
    --epochs $EP --lora-rank 8 --lora-lr 1e-4 $LIM --seed $S --tag $TAG --max-hours 6.3 --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/jan01; cp results/samft/$TAG.json ~/sodsam/up/jan01/
echo "RLORA_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
