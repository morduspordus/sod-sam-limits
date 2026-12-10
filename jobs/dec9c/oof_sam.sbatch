#!/bin/bash
#SBATCH -J sod_oofsam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_oofsam_%j.log
# Experiment 1, stage 2: the out-of-fold Samba maps of DUTS-TR as the SOD model "samba_oof" (every other dataset
# links to the released Samba's maps and SAM outputs), then SAM 2.1's zoom-in prompt on them (with probabilities).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
M=~/samba/preds_oof/merged/DUTS-TR; mkdir -p $M
for F in A B; do
  n=$(ls ~/samba/preds_oof/fold$F/DUTS-TR-$F/Mamba | wc -l); echo "fold $F predicted $n"; [ $n -ge 5276 ] || exit 5
  ln -sf ~/samba/preds_oof/fold$F/DUTS-TR-$F/Mamba/*.png $M/
done
echo "merged $(ls $M | wc -l)"; [ $(ls $M | wc -l) = 10553 ] || exit 6
O=$SODSAM_OUT/samba_oof; mkdir -p $O
for d in MSOD MSRA-B1K MSRA-B4K DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS SOC-Val; do
  [ -e $O/$d ] || ln -s $SODSAM_OUT/samba/$d $O/$d
done
$PY scripts/run_sod.py --model samba_oof --import-dir ~/samba/preds_oof/merged --datasets DUTS-TR
echo "imported $(ls $O/DUTS-TR/sod | wc -l)"
$PY scripts/run_sam.py --sod-model samba_oof --prompt mask_zoom --save-probs --datasets DUTS-TR
echo "sam $(ls $O/DUTS-TR/sam_mask_zoom | wc -l)"
echo OOFSAM_DONE
