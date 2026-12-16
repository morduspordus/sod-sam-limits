#!/bin/bash
#SBATCH -J sod_a16lora
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 7:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_lora_%A_%a.log
# Dec 16 review: LoRA (rank 8, alpha 16 = scale 2, qkv of every Hiera block) + the mask decoder, the recipe of
# Table S-samft2 (samft2.sbatch / dec10 samft_seeds.sbatch: 8 epochs, lr 3e-5, LoRA lr 1e-4), trained on the
# out-of-fold Samba maps of DUTS-TR as the decoder of Table S-oof (--sod-model samba_oof --train-dataset DUTS-TR),
# selected on MSOD + MSRA-B1K, applied to the released Samba's maps (samba_oof links them) of the benchmarks + SOC-Val,
# paired bootstrap against the Samba map. Submit one task per seed (--array=S). --max-hours 5 is only a guard so that
# the test evaluation fits in the job (8 epochs are expected to take ~4 h).
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
gpu_check
S=$SLURM_ARRAY_TASK_ID
TAG=samba_oof_samft_lora_s$S
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-5 \
    --lora-rank 8 --lora-lr 1e-4 --seed $S --tag $TAG --max-hours 5.0 --test-datasets $BENCH SOC-Val
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP2/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP2/${TAG}_boot.json
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo LORA_DONE
