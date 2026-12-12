#!/bin/bash
#SBATCH -J sod_halfft
#SBATCH --nice=100
# Partition and GPU on the command line: VISION and ALL twins (twin.sh).
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec12_halfft_%A_%a.log
# Dec 11 reviews (TPAMI W4/Q3, IJCV W5/Q5), stage 2 after half_prep.sbatch: SAM 2.1's mask decoder fine-tuned on
# MSRA-B4K exactly as the paper's MSRA-B4K decoder (samba_samft, 8 epochs, lr 3e-5, validation on MSOD + MSRA-B1K),
# but with the maps of the half-DUTS-TR Samba models (samba_half) as its input. Training seeds 0/1/2 = tasks 0/1/2.
# Tested on the benchmarks + SOC-Val and bootstrapped against the released Samba map, as dtr_sub.sbatch.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
source ~/sodsam/code_dec9/jobs/dec12/twin.sh
twin_lock
gpu_check
S=$SLURM_ARRAY_TASK_ID; TAG=samba_half_samft_s$S
echo "job $SLURM_JOB_ID task $S host $(hostname) $(date +%H:%M) TAG=$TAG"
n=$(ls $SODSAM_OUT/samba_half/MSRA-B4K/sod | wc -l); [ "$n" = 3950 ] || { echo "samba_half maps: $n"; exit 3; }
$PY scripts/finetune_sam_decoder.py --sod-model samba_half --train-dataset MSRA-B4K --epochs 8 --seed $S --tag $TAG \
    --max-hours 1.3 --test-datasets $BENCH SOC-Val
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/dec12
cp results/samft/$TAG.json ~/sodsam/up/dec12/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val --tag half_$TAG --workers 4
cp results/bootstrap/half_$TAG.json ~/sodsam/up/dec12/${TAG}_boot.json
echo "HALFFT_DONE $(date +%H:%M)"
