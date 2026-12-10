#!/bin/bash
#SBATCH -J sod_ooftr
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 2:00:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec9c_ooftr_%A_%a.log
# Experiment 1, stage 3: the fusion head (zoom-in prompt, seeds 0-2) and the fine-tuned SAM decoder trained on the
# out-of-fold Samba maps of DUTS-TR, selected on MSOD + MSRA-B1K, applied to the released Samba maps of the
# benchmarks; paired bootstrap against the Samba map.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
mkdir -p $UP/oof
T=$SLURM_ARRAY_TASK_ID
if [ $T -le 2 ]; then
  TAG=samba_hz_oof_s$T
  $PY scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 5 --train-dataset DUTS-TR \
      --seed $T --tag $TAG --test-datasets $BENCH SOC-Val
  cp results/head/$TAG.json $UP/oof/
else
  TAG=samba_oof_samft
  $PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --tag $TAG --max-hours 1.4
  cp results/samft/$TAG.json $UP/oof/
fi
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/oof/
echo OOFTR_DONE
