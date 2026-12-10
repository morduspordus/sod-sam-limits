#!/bin/bash
#SBATCH -J sod_samft2
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 2:00:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec9c_samft2_%A_%a.log
# Experiment 4: a stronger adaptation of SAM 2.1 on MSRA-B4K (epoch selected on MSOD + MSRA-B1K), per SOD model:
#   tasks 0/1 (samba/selfreformer): the mask decoder for 20 epochs at lr 1e-4 (round 4: 8 epochs at 3e-5)
#   tasks 2/3 (samba/selfreformer): LoRA (rank 8) on the image encoder's attention + the decoder, as many epochs as fit
# then the paired bootstrap against the SOD map on the benchmarks and SOC-Val. SMOKE=1: 48 images, 1 epoch, ECSSD.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
SODS=(samba selfreformer samba selfreformer); SOD=${SODS[$SLURM_ARRAY_TASK_ID]}
if [ $SLURM_ARRAY_TASK_ID -le 1 ]; then
  TAG=${SOD}_samft_long; ARGS="--epochs 20 --lr 1e-4"
else
  TAG=${SOD}_samft_lora; ARGS="--epochs ${LORA_EPOCHS:-8} --lr 3e-5 --lora-rank 8 --lora-lr 1e-4"
fi
TESTS="$BENCH SOC-Val"
if [ "$SMOKE" = 1 ]; then TAG=${TAG}_smoke; ARGS="$ARGS --epochs 1 --limit 48"; TESTS=ECSSD; fi
echo "SOD=$SOD TAG=$TAG ARGS=$ARGS"
$PY scripts/finetune_sam_decoder.py --sod-model $SOD $ARGS --tag $TAG --max-hours 1.45 --test-datasets $TESTS
mkdir -p $UP/samft2
cp results/samft/$TAG.json $UP/samft2/
if [ "$SMOKE" != 1 ]; then
  $PY scripts/bootstrap_ci.py --maps sod=$SOD:sod x=$TAG:sod --compare x-sod --datasets $TESTS --tag $TAG --workers 4
  cp results/bootstrap/$TAG.json $UP/samft2/
fi
echo SAMFT2_DONE
