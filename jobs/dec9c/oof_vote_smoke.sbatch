#!/bin/bash
#SBATCH -J sod_vtsmoke
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=32G -t 0:40:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_vtsmoke_%j.log
# Smoke test of oof_vote_tune / oof_vote_eval: 50 DUTS-TR images, tiny search, short evaluation (files carry _lim50).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
for P in paper none; do
  $PY scripts/tune2.py --sod-model samba_oof --prompt mask_zoom --datasets DUTS-TR --unary linear --pairwise $P \
      --output binary --tune-half all --n-random 4 --rounds 1 --n-refine 2 --seed 0 --workers 8 --limit 50 --mem-budget 48 || echo TUNEFAIL
done
ls -la results/tune2/samba_oof_*lim50*
$PY scripts/fuse_eval.py --sod-model samba --prompt mask_zoom --methods sod \
    v2:results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_paper_binary_all_lim50.json \
    v2:results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_none_binary_all_lim50.json \
    --datasets DUTS-TE SOC-Val --limit 30 --tag smoke_oofvote --workers 8 || echo EVALFAIL
echo SMOKE_END
