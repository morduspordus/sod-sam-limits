#!/bin/bash
#SBATCH -J sod_f17pred
#SBATCH -p VISION -A vision_group --qos=vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608
#SBATCH -c 6 --mem=32G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec17_floatpred_%j.log
# Dec 17 (CVIU reviews, 8-bit saturation): the released Samba rerun with its official test code (released weights, the
# same preprocessing and output size) on the tuning sets (MSOD, MSRA-B = MSRA-B1K + MSRA-B4K), the five benchmarks and
# SOC-Val, keeping the float map before cv2.imwrite's rounding and the raw logits (scripts/samba_float_pred.py) in
# ~/sodsam/output/samba_float/<dataset>/<id>.npz, and the rerun PNGs in ~/sodsam/output/samba_float/png/<dataset>.
# MSRA-B1K and MSRA-B4K are links to MSRA-B (the vote's dataset names). Ada only (Samba's kernels have no sm_120 build).
set -e
O=~/sodsam/output/samba_float
SETS="MSOD MSRA-B DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS SOC-Val"
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
nvidia-smi -L
mkdir -p $O
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
~/venvs/samba/bin/python -u ~/sodsam/code_dec9/scripts/samba_float_pred.py --out $O --datasets $SETS --num_thread 4 \
    --model_path ./checkpoints/Samba/rgb_datasets/Samba_rgb.pth
for d in $SETS; do
  n=$(ls $O/$d | wc -l); p=$(ls $O/png/$d | wc -l); t=$(grep -c . rgb_dataset/$d/test.txt)
  echo "$d npz $n png $p list $t"; [ "$n" = "$t" ] && [ "$p" = "$t" ] || { echo "count mismatch $d"; exit 5; }
done
for d in MSRA-B1K MSRA-B4K; do [ -e $O/$d ] || ln -s $O/MSRA-B $O/$d; done
du -sh $O
echo "FLOATPRED_DONE $(TZ=UTC date +%H:%M) UTC"
