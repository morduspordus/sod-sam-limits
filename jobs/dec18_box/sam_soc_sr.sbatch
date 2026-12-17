#!/bin/bash
#SBATCH -J sod_b18soc
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=24G -t 0:59:00
#SBATCH -o /u801/oveksler/sodsam/dec18_soc_%j.log
# Dec 18: SelfReformer SOC-Val, the two box prompts and the paper prompt rerun (_chk18); the rest ran on the local GPU.
source ~/sodsam/code_dec18/jobs/dec18_box/common.sh
gpu_check
$PY -I scripts/run_sam.py --sod-model selfreformer --prompt mask_zoom_box mask_zoom_logit_box --datasets SOC-Val
$PY -I scripts/run_sam.py --sod-model selfreformer --prompt mask_zoom --suffix _chk18 --datasets SOC-Val
for p in mask_zoom_box mask_zoom_logit_box mask_zoom_chk18; do echo $p $(ls $SODSAM_OUT/selfreformer/SOC-Val/sam_$p | grep -c "_3.png$"); done
echo "B18SOC_DONE $(TZ=UTC date +%H:%M) UTC"
