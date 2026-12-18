#!/bin/bash
#SBATCH -J sod_n17t8
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 20:00:00
#SBATCH -o /u801/oveksler/sodsam/dec17n_tr8_%A_%a.log
# Dec 17 review, faithful non-SAM control (arm A'): SAM 2.1's model with the ImageNet Hiera-L run in its own timm code
# as the trunk (--init imagenet_hiera_timm: position embedding resampled to 1024 by timm; random neck / prompt encoder
# / decoder; LoRA rank 8 on its qkv; neck, mask-prompt branch, no_mem_embed also trained; no dynamic multimask
# fallback), otherwise as run.sbatch tasks 0-2 (out-of-fold DUTS-TR maps, 8 epochs, lr 3e-5 / LoRA 1e-4, accum 8,
# selection on MSOD + MSRA-B1K, released Samba's maps at test, paired bootstrap). Seeds = tasks 0-2.
source ~/sodsam/code_dec9/jobs/dec17_nonsam/common.sh
gpu_check
nvidia-smi --query-gpu=name --format=csv,noheader
S=$SLURM_ARRAY_TASK_ID; TAG=nonsam_timm_lora8_s$S
$PY scripts/finetune_sam_decoder.py --init imagenet_hiera_timm --no-dyn-fallback --hiera-weights $HIERA_W \
    --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-5 --lora-rank 8 --lora-lr 1e-4 --max-hours 18.0 \
    --seed $S --tag $TAG --test-datasets $BENCH SOC-Val
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP3/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP3/${TAG}_boot.json
$PY scripts/dec17_nonsam.py check-run $UP3/$TAG.json $UP3/${TAG}_boot.json
df -h ~ | tail -1
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo TRUN_DONE
