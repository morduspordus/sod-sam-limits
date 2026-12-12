#!/bin/bash
#SBATCH -J sod_oofns
#SBATCH --nice=100
# Partition and GPU on the command line: VISION and ALL twins (twin.sh).
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec12_oofns_%A_%a.log
# Dec 11 reviews (IJCV W5/Q5, "SAM-free twin"): the fusion head trained on the out-of-fold Samba maps of DUTS-TR
# exactly as samba_hz_oof_s<seed> (oof_train.sbatch: zoom-in prompt, 30 epochs, selection on MSOD + MSRA-B1K), but
# without SAM's inputs (image and SOD map only, as the cross-fitted head without SAM). Seeds 0/1/2 = tasks 0/1/2.
# Paired bootstrap against the released Samba map on the benchmarks + SOC-Val.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
source ~/sodsam/code_dec9/jobs/dec12/twin.sh
twin_lock
gpu_check
T=$SLURM_ARRAY_TASK_ID; TAG=samba_hz_oof_nosam_s$T
echo "job $SLURM_JOB_ID task $T host $(hostname) $(date +%H:%M) TAG=$TAG"
$PY scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --epochs 30 --workers 5 --inputs rgb sod \
    --train-dataset DUTS-TR --seed $T --tag $TAG --test-datasets $BENCH SOC-Val
mkdir -p ~/sodsam/up/dec12
cp results/head/$TAG.json ~/sodsam/up/dec12/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json ~/sodsam/up/dec12/${TAG}_boot.json
echo "OOFNS_DONE $(date +%H:%M)"
