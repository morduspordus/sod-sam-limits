#!/bin/bash
#SBATCH -J sod_null
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=96G -t 10:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9_null_%x_%j.log
# Dec 9 reviews (TPAMI W1): the vote with SAM-free masks (KIND = perm | tta | ens, make_null_prompts.py), tuned
# and evaluated exactly as the paper's vote for Samba.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
echo "KIND=$KIND"
$PY scripts/make_null_prompts.py --sod-model samba --kind $KIND --datasets $TUNE $BENCH --workers 8
$PY scripts/tune2.py --sod-model samba --prompt null_$KIND --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 8 --mem-budget 40
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_null_${KIND}_linear_paper_binary_all.json
$PY scripts/fuse_eval.py --sod-model samba --prompt null_$KIND --methods sod sam_conf "v2:$J" --tag samba_null_$KIND --workers 8
cp $J results/eval_samba_null_$KIND.json $UP/
echo NULL_DONE
