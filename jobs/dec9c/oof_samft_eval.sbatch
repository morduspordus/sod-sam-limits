#!/bin/bash
#SBATCH -J sod_oofev
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:30:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_oofev_%j.log
# Experiment 1, stage 3 for the fine-tuned decoder only (task 3 of oof_train.sbatch, job 1791378_3): training stopped
# after 6 epochs (--max-hours 1.4) and saved the selected state results/samft/samba_oof_samft.pt, but the test
# evaluation reached the 2 h limit of the job. Evaluate the saved state on all test sets, then the bootstrap.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
mkdir -p $UP/oof
TAG=samba_oof_samft
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 3; }
tr "\r" "\n" < ~/sodsam/dec9c_ooftr_1791378_3.log | grep -a "^epoch" > $UP/oof/${TAG}_trainlog.txt
cat $UP/oof/${TAG}_trainlog.txt
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --tag $TAG --eval-only
cp results/samft/$TAG.json $UP/oof/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/oof/
echo OOFEV_DONE
