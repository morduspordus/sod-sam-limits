#!/bin/bash
#SBATCH -J thur_eval
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=48G -t 1:59:00
#SBATCH -a 0-7
#SBATCH -o /u801/oveksler/sodsam/dec24_thur_eval_%A_%a.log
# Dec 24, THUR15K stage 4 (--eval-only, as dec23_heldout/gpu.sbatch steps 3-4, same tags, so the held-out evaluation
# reads every rung under its *_ho or adapter tag; the results jsons of code_dec23 are copied aside first):
#   0      our heads (first runs), Samba and SelfReformer               1-3  DUTS-TR heads without/with embedding, seed T-1
#   4-6    DUTS-TR decoder and decoder + LoRA, seed T-4                 7    colour-region heads s0-2 (code_dec18) on
#                                                                          HRSOD-TE-1k, UHRSD-TE-1k, THUR15K (*_ho)
T=$SLURM_ARRAY_TASK_ID
if [ $T = 7 ]; then export CODE=code_dec18; fi
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
gpu_check
for d in samba samba_oof; do [ -d $SODSAM_OUT/$d/$DS/sam_mask_zoom ] || { echo "missing $d SAM outputs"; exit 3; }; done
if [ $T != 7 ]; then mkdir -p results/backup_dec24_thur_t$T; cp results/head/*_ho.json results/samft/*.json results/backup_dec24_thur_t$T/ 2>/dev/null || true; fi
case $T in
  0) $RUN scripts/train_head.py --sod-model samba --prompt mask_zoom --eval-only ckpt/samba_hz.pt          --val-datasets MSOD --test-datasets $DS --tag samba_hz_ho
     $RUN scripts/train_head.py --sod-model selfreformer --prompt mask_zoom --eval-only ckpt/selfreformer_hz.pt          --val-datasets MSOD --test-datasets $DS --tag selfreformer_hz_ho ;;
  1|2|3) S=$((T - 1))
     $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --eval-only results/head/samba_hz_oof_s$S.pt          --val-datasets MSOD --test-datasets $DS --tag samba_hz_oof_s${S}_ho
     $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --sam-embed --embed-live          --eval-only results/head/samba_hz_oof_emb_s$S.pt --val-datasets MSOD --test-datasets $DS --tag samba_hz_oof_emb_s${S}_ho ;;
  4|5|6) S=$((T - 4)); D=$([ $S = 0 ] && echo samba_oof_samft || echo samba_oof_samft_s$S)
     $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --eval-only --tag $D --test-datasets $DS
     $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 --eval-only          --tag samba_oof_samft_lora_s$S --test-datasets $DS ;;
  7) for S in 0 1 2; do
       $RUN scripts/train_head.py --sod-model samba_oof --prompt colreg --eval-only results/head/samba_hz_oof_colreg_s$S.pt            --val-datasets MSOD --test-datasets HRSOD-TE-1k UHRSD-TE-1k $DS --tag samba_hz_oof_colreg_s${S}_ho
     done ;;
esac
echo "THUR_EVAL_DONE $(TZ=UTC date +%H:%M) UTC"
