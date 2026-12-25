#!/bin/bash
#SBATCH -J seeds34
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:59:00
#SBATCH -a 0-7
#SBATCH -o /u801/oveksler/sodsam/dec24_seeds_%A_%a.log
# Dec 24 (reviews dec24f): seeds 3 and 4 of the rungs that carry claims, each exactly as its seeds 0-2.
#   0,1  head on MSRA-B4K (results/heads/samba_hz_s1.json args; code_dec18 train_head)        samba_hz_s3, _s4
#   2,3  DUTS-TR out-of-fold head (dec9/oof_train.sbatch, val MSOD + MSRA-B1K)                 samba_hz_oof_s3, _s4
#   4,5  DUTS-TR head with the colour-region stand-ins (dec24_colreg/head.sbatch)               samba_hz_oof_colreg_s3, _s4
#   6,7  DUTS-TR decoder (dec10/samft_seeds.sbatch tasks 2/3, code_dec9: 8 epochs, --max-hours 1.4, test MSOD;
#        the benchmarks follow in eval_dec.sbatch)                                              samba_oof_samft_s3, _s4
set -e
T=$SLURM_ARRAY_TASK_ID; S=$(( 3 + T % 2 ))
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC S=$S"
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
if [ $T -le 5 ]; then
  source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
  case $T in
    0|1) TAG=samba_hz_s$S;            A="--sod-model samba --train-dataset MSRA-B4K --prompt mask_zoom" ;;
    2|3) TAG=samba_hz_oof_s$S;        A="--sod-model samba_oof --train-dataset DUTS-TR --prompt mask_zoom" ;;
    4|5) TAG=samba_hz_oof_colreg_s$S; A="--sod-model samba_oof --train-dataset DUTS-TR --prompt colreg" ;;
  esac
  [ -e $SODSAM_OUT/$TAG ] && { echo "exists $SODSAM_OUT/$TAG (not overwritten)"; exit 3; }
  $PY -I scripts/train_head.py $A --epochs 30 --workers 5 --val-datasets MSOD MSRA-B1K --seed $S --tag $TAG \
      --test-datasets $BENCH
  mkdir -p ~/sodsam/up/dec24_seeds && cp results/head/$TAG.json ~/sodsam/up/dec24_seeds/
else
  source ~/sodsam/code_dec9/jobs/dec9/common.sh
  gpu_check
  TAG=samba_oof_samft_s$S
  [ -e results/samft/$TAG.pt ] && { echo "exists results/samft/$TAG.pt (not overwritten)"; exit 3; }
  $PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --seed $S --tag $TAG \
      --max-hours 1.4 --test-datasets MSOD
  [ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
  mkdir -p ~/sodsam/up/dec24_seeds && cp results/samft/$TAG.json ~/sodsam/up/dec24_seeds/${TAG}_train.json
fi
echo "SEEDS_DONE $(TZ=UTC date +%H:%M) UTC"
