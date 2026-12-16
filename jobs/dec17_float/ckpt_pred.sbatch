#!/bin/bash
#SBATCH -J sod_f17ck
#SBATCH -p VISION -A vision_group --qos=vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608
#SBATCH -c 6 --mem=32G -t 1:59:00
#SBATCH --array=0-4%1
#SBATCH -o /u801/oveksler/sodsam/dec17_ckpred_%A_%a.log
# Dec 17 (CVIU reviews, saturation across checkpoints): the benchmark maps of the fold-A Samba checkpoints of Table
# suppl_epochs (their earlier maps, ~/samba/preds_ep, were deleted), regenerated with Samba's official test code
# (scripts/samba_float_pred.py --no-float writes exactly test_rgb_sodsam.py's PNGs) into
# ~/sodsam/output/samba_float/ckpt/<tag>/png/<dataset>. Epoch 50 is samba_halfA, whose maps exist. %1: one GPU at a time.
set -e
CKS=(oof_early/samba_A_ep2 oof_early/samba_A_ep5 oof_early/samba_A_ep8 oof/samba_A_ep30 oof/samba_A_ep40)
TAGS=(A_early_ep2 A_early_ep5 A_early_ep8 A_ep30 A_ep40)
CK=~/samba/Samba/checkpoints/${CKS[$SLURM_ARRAY_TASK_ID]}.pth
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
O=~/sodsam/output/samba_float/ckpt/$TAG
SETS="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC: $CK -> $O"
[ -s $CK ] || { echo "missing $CK"; exit 3; }
nvidia-smi -L
mkdir -p $O
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
~/venvs/samba/bin/python -u ~/sodsam/code_dec9/scripts/samba_float_pred.py --out $O --datasets $SETS --num_thread 4 \
    --model_path $CK --no-float
for d in $SETS; do
  p=$(ls $O/png/$d | wc -l); t=$(grep -c . rgb_dataset/$d/test.txt)
  echo "$d png $p list $t"; [ "$p" = "$t" ] || { echo "count mismatch $d"; exit 5; }
done
du -sh $O
echo "CKPRED_DONE $(TZ=UTC date +%H:%M) UTC"
