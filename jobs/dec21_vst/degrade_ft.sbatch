#!/bin/bash
#SBATCH -J sod_degft
#SBATCH --nice=160
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec22_degft_%A_%a.log
# Dec 22 (draft7 review, major 4): SAM's decoder (paper prompt, decoder only) trained on fold A's predicted half of
# DUTS-TR (scripts/dec22_ft_ids.py) with the out-of-fold maps (control, samba_oof, F^max .966) or the same maps with
# object-like errors (degraded, samba_oofobj, F^max ~.927 as the half models on MSRA-B4K;
# scripts/dec22_degrade_objlike.py). Same images, labels and test maps (Samba's).
#   0-2  control   seed 0-2  tag samba_oofodd_samft_s<seed>
#   3-5  degraded  seed 0-2  tag samba_oofobj_samft_s<seed>
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
[ -s results/dec22_degrade/odd_ids.txt ] && [ -s results/dec22_degrade/objlike.json ] || { echo "no degraded maps"; exit 4; }
T=$SLURM_ARRAY_TASK_ID; SEED=$((T % 3))
if [ $T -lt 3 ]; then SOD=samba_oof; TAG=samba_oofodd_samft_s$SEED; else SOD=samba_oofobj; TAG=samba_oofobj_samft_s$SEED; fi
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $TAG"; exit 4; }
echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG sod $SOD seed $SEED"
$PY -I scripts/dec22_ft_ids.py --ids-file results/dec22_degrade/odd_ids.txt -- --sod-model $SOD --train-dataset DUTS-TR \
  --epochs 8 --max-hours 1.4 --seed $SEED --tag $TAG --test-datasets $BENCH || exit 4
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH --tag $TAG --workers 3
mkdir -p $UP/degrade
cp results/samft/$TAG.json $UP/degrade/
cp results/bootstrap/$TAG.json $UP/degrade/${TAG}_boot.json
echo "DEGFT_DONE $(TZ=UTC date +%H:%M) UTC"
