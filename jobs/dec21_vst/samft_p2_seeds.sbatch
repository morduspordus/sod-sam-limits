#!/bin/bash
#SBATCH -J sod_samftp2s
#SBATCH --nice=100
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec22_samftp2s_%A_%a.log
# Dec 22 (draft7 review, major 4): seeds 1 and 2 of the box-prompt adapted SAMs of samft_p2.sbatch (seed 0), same
# arguments. Tasks 0-3 here (-t 1:59); tasks 4-5 (LoRA, --max-hours 5) are submitted separately with -t 6:59.
#   0/1  decoder, MSRA-B4K                 seed 1/2   tag samba_samft_p2_s1/_s2
#   2/3  decoder, DUTS-TR out-of-fold maps seed 1/2   tag samba_oof_samft_p2_s1/_s2
#   4/5  decoder and LoRA, DUTS-TR         seed 1/2   tag samba_oof_samft_lora_p2_s1/_s2
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
grep -q 'PROMPT == "logit_box"' scripts/finetune_sam_decoder.py || { echo "old code"; exit 4; }
T=$SLURM_ARRAY_TASK_ID; SEED=$((T % 2 + 1))
case $((T / 2)) in
  0) SOD=samba;     BASE=samba_samft_p2;          ARGS="--train-dataset MSRA-B4K --epochs 8 --max-hours 1.4" ;;
  1) SOD=samba_oof; BASE=samba_oof_samft_p2;      ARGS="--train-dataset DUTS-TR --epochs 8 --max-hours 1.4" ;;
  2) SOD=samba_oof; BASE=samba_oof_samft_lora_p2; ARGS="--train-dataset DUTS-TR --epochs 8 --lr 3e-5 --lora-rank 8 --lora-lr 1e-4 --max-hours 5.0" ;;
esac
TAG=${BASE}_s$SEED
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $TAG"; exit 4; }
echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG seed $SEED args $ARGS"
$PY -I scripts/finetune_sam_decoder.py --sod-model $SOD $ARGS --prompt logit_box --seed $SEED --tag $TAG --test-datasets $BENCH
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH --tag $TAG --workers 5
mkdir -p $UP/samft_p2
cp results/samft/$TAG.json $UP/samft_p2/
cp results/bootstrap/$TAG.json $UP/samft_p2/${TAG}_boot.json
echo "SAMFTP2S_DONE $(TZ=UTC date +%H:%M) UTC"
