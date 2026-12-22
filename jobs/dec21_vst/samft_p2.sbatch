#!/bin/bash
#SBATCH -J sod_samftp2
#SBATCH --nice=100
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec22_samftp2_%A_%a.log
# Dec 22 (CVIU review concern 4): the adapted SAMs of Table 5 retrained with the box prompt (finetune_sam_decoder.py
# --prompt logit_box), one seed each, exactly the original arguments otherwise:
#   task 0  decoder, MSRA-B4K                 (round-4 samft.sbatch: --epochs 8)                      tag samba_samft_p2
#   task 1  decoder, DUTS-TR out-of-fold maps (dec9c oof_train.sbatch task 3: --epochs 8 --max-hours 1.4) tag samba_oof_samft_p2
#   task 2  decoder and LoRA, DUTS-TR out-of-fold maps (dec16_adapt lora.sbatch: --lora-rank 8 --lora-lr 1e-4,
#           --max-hours 5; submitted separately with -t 6:59)                                       tag samba_oof_samft_lora_p2
# Tested on the five benchmarks; paired bootstrap against the Samba map.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
grep -q 'PROMPT == "logit_box"' scripts/finetune_sam_decoder.py || { echo "old code"; exit 4; }
grep -q "prompt check ok" ~/sodsam/dec22_p2check_*.log || { echo "prompt check not passed"; exit 4; }
T=$SLURM_ARRAY_TASK_ID
case $T in
  0) SOD=samba;     TAG=samba_samft_p2;          ARGS="--train-dataset MSRA-B4K --epochs 8 --max-hours 1.4" ;;
  1) SOD=samba_oof; TAG=samba_oof_samft_p2;      ARGS="--train-dataset DUTS-TR --epochs 8 --max-hours 1.4" ;;
  2) SOD=samba_oof; TAG=samba_oof_samft_lora_p2; ARGS="--train-dataset DUTS-TR --epochs 8 --lr 3e-5 --lora-rank 8 --lora-lr 1e-4 --max-hours 5.0" ;;
esac
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $TAG"; exit 4; }
echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG args $ARGS"
$PY -I scripts/finetune_sam_decoder.py --sod-model $SOD $ARGS --prompt logit_box --seed 0 --tag $TAG --test-datasets $BENCH
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH --tag $TAG --workers 5
mkdir -p $UP/samft_p2
cp results/samft/$TAG.json $UP/samft_p2/
cp results/bootstrap/$TAG.json $UP/samft_p2/${TAG}_boot.json
echo "SAMFTP2_DONE $(TZ=UTC date +%H:%M) UTC"
