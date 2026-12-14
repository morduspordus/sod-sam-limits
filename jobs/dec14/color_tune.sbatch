#!/bin/bash
#SBATCH -J sod_coltune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH --array=0-7
#SBATCH -o /u801/oveksler/sodsam/dec14_coltune_%A_%a.log
# Dec 14: does a per-image color model of the salient object help the vote? (sodsam/colormodel.py, fusion2 +color /
# +colagree / sod). The paper's search (300 random settings, 2 rounds of 80, seed 0) on all tuning images (MSOD +
# MSRA-B1K + MSRA-B4K). The vote + color runs start from the paper's vote (g_c = 0 at its lower bound is exactly the
# paper's model), so they cannot end below it on the tuning images. CPU only.
#   0/4 vote + color (GMMs from the SOD mask and its complement)       samba / selfreformer
#   1/5 vote + colagree (GMMs where SOD and SAM's majority agree)
#   2/6 SAM-free: SOD map + color, Potts pairwise (control)
#   3/7 SAM-free: SOD map alone, Potts pairwise (control without color)
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer); SOD=${SODS[$((T / 4))]}
UNS=(linear+color linear+colagree sod+color sod); UN=${UNS[$((T % 4))]}
PWS=(paper paper potts potts); PW=${PWS[$((T % 4))]}
REF=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
INIT=""
[ "$PW" = paper ] && INIT="--init $REF"
$PY scripts/tune2.py --sod-model $SOD --prompt mask_zoom --datasets $TUNE --unary $UN --pairwise $PW \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 32 $INIT
J=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_${UN}_${PW}_binary_all.json
[ -s "$J" ] || exit 4
mkdir -p ~/sodsam/up/dec14 && cp "$J" ~/sodsam/up/dec14/
echo COLTUNE_DONE
