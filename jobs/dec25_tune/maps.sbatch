#!/bin/bash
#SBATCH -J tune_maps
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=48G -t 1:59:00
#SBATCH -a 0-7
#SBATCH -o /u801/oveksler/sodsam/dec25_tune_maps_%A_%a.log
# Dec 25 (reviews dec25, held-out at a threshold chosen on the tuning images): the maps of every rung of the held-out
# family on the validation images MSOD + MSRA-B1K, so that each map's threshold can be chosen there
# (scripts/dec24_heldout_holm.py --measure ftune). Exactly as jobs/dec24_thur/eval.sbatch, with the tuning images as test sets:
#   0      our head (first run), new tag samba_hz_tune               1-3  DUTS-TR heads without/with embedding, seed T-1, *_tune
#   4-6    DUTS-TR decoder and decoder + LoRA, seed T-4 (tag = checkpoint name, maps to output/<tag>/MSOD|MSRA-B1K, new;
#          the code_dec23 results/samft/<tag>.json that eval-only rewrites is backed up first)
#   7      colour-region heads s0-2 (code_dec18), *_tune
T=$SLURM_ARRAY_TASK_ID
if [ $T = 7 ]; then export CODE=code_dec18; fi
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
gpu_check
TDS="MSOD MSRA-B1K"
mkdir -p results/backup_dec25_tune_t$T; cp results/samft/*.json results/backup_dec25_tune_t$T/ 2>/dev/null || true
case $T in
  0) $RUN scripts/train_head.py --sod-model samba --prompt mask_zoom --eval-only ckpt/samba_hz.pt --val-datasets MSOD --test-datasets $TDS --tag samba_hz_tune ;;
  1|2|3) S=$((T - 1))
     $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --eval-only results/head/samba_hz_oof_s$S.pt --val-datasets MSOD --test-datasets $TDS --tag samba_hz_oof_s${S}_tune
     $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --sam-embed --embed-live --eval-only results/head/samba_hz_oof_emb_s$S.pt --val-datasets MSOD --test-datasets $TDS --tag samba_hz_oof_emb_s${S}_tune ;;
  4|5|6) S=$((T - 4)); D=$([ $S = 0 ] && echo samba_oof_samft || echo samba_oof_samft_s$S)
     $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --eval-only --tag $D --test-datasets $TDS
     $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 --eval-only --tag samba_oof_samft_lora_s$S --test-datasets $TDS ;;
  7) for S in 0 1 2; do
       $RUN scripts/train_head.py --sod-model samba_oof --prompt colreg --eval-only results/head/samba_hz_oof_colreg_s$S.pt --val-datasets MSOD --test-datasets $TDS --tag samba_hz_oof_colreg_s${S}_tune
     done ;;
esac
echo "TUNE_MAPS_DONE $(TZ=UTC date +%H:%M) UTC"
