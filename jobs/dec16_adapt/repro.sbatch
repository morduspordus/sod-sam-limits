#!/bin/bash
#SBATCH -J sod_a16rep
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 1:30:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_repro_%j.log
# Dec 16 review (adapted SAM on out-of-fold DUTS-TR maps): show that the pipeline reproduces stored numbers before the
# runs, then smoke-test the new LoRA run. From saved states (copied to repro_* tags so no stored map is overwritten):
#  (a) the out-of-fold DUTS-TR decoder, seed 0 (Table S-oof): ECSSD F^max of results/samft/samba_oof_samft.json
#  (b) LoRA + decoder on MSRA-B4K, seed 1 (Table S-samft2, trained on this ADA node type): ECSSD
#  (c) smoke: LoRA + decoder on samba_oof / DUTS-TR, 48 images, 1 epoch, test ECSSD
# (the head + SAM features is checked in repro_head.sbatch)
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
gpu_check
for t in samba_oof_samft samba_samft_lora_s1; do cp results/samft/$t.pt results/samft/repro_$t.pt; done
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --tag repro_samba_oof_samft \
    --eval-only --test-datasets ECSSD
$PY scripts/dec16_adapt.py check-f results/samft/repro_samba_oof_samft.json results/samft/samba_oof_samft.json ECSSD
$PY scripts/finetune_sam_decoder.py --sod-model samba --lora-rank 8 --tag repro_samba_samft_lora_s1 \
    --eval-only --test-datasets ECSSD
$PY scripts/dec16_adapt.py check-f results/samft/repro_samba_samft_lora_s1.json results/samft/samba_samft_lora_s1.json \
    ECSSD
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-5 \
    --lora-rank 8 --lora-lr 1e-4 --limit 48 --tag samba_oof_samft_lora_smoke --test-datasets ECSSD
cp results/samft/repro_*.json results/samft/samba_oof_samft_lora_smoke.json $UP2/
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo REPRO_DONE
