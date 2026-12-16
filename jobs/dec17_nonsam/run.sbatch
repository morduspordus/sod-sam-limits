#!/bin/bash
#SBATCH -J sod_n17run
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 9:30:00
#SBATCH -o /u801/oveksler/sodsam/dec17n_run_%A_%a.log
# Dec 17 review: controls of the LoRA + decoder run of Table S-adapt-oof (jobs/dec16_adapt/lora.sbatch: rank 8,
# alpha 16, lr 3e-5 decoder / 1e-4 LoRA, accum 8, epoch selected on MSOD + MSRA-B1K, applied to the released Samba's
# maps of the benchmarks + SOC-Val, paired bootstrap against the Samba map). Submit with --array=0-9%3.
#  tasks 0-2  A:  the same model and training without SAM's pretraining (--init imagenet_hiera: ImageNet Hiera-L
#                 trunk with calibrated position embedding, random neck / prompt encoder / decoder; neck, mask-prompt branch, no_mem_embed also trained;
#                 no dynamic multimask fallback), out-of-fold DUTS-TR maps, 8 epochs, seeds 0-2
#  task  3    A, 20 epochs, seed 0 (a randomly initialized decoder may need more than 8 epochs)
#  tasks 4-6  B1: SAM LoRA + decoder on the random 3950-image subset of DUTS-TR (subset seed 0) of dtr_sub.sbatch,
#                 out-of-fold maps, seeds 0-2
#  tasks 7-9  B2: SAM LoRA + decoder on MSRA-B4K with the half-DUTS-TR Samba models' maps (samba_half), as
#                 dec12/half_samft.sbatch, seeds 0-2
# --max-hours is only a guard so that the test evaluation fits in the job.
source ~/sodsam/code_dec9/jobs/dec17_nonsam/common.sh
gpu_check
T=$SLURM_ARRAY_TASK_ID
LORA="--lr 3e-5 --lora-rank 8 --lora-lr 1e-4"
NS="--init imagenet_hiera --no-dyn-fallback --hiera-weights $HIERA_W --hiera-pos $HIERA_POS"
[ -s $HIERA_POS ] || { echo "missing $HIERA_POS"; exit 3; }
case $T in
  0|1|2) S=$T; TAG=nonsam_lora_s$S
         ARGS="$NS --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --max-hours 6.0" ;;
  3)     S=0; TAG=nonsam_lora_e20_s0
         ARGS="$NS --sod-model samba_oof --train-dataset DUTS-TR --epochs 20 --max-hours 8.0" ;;
  4|5|6) S=$((T-4)); TAG=samba_oof_sub3950_lora_s$S
         ARGS="--sod-model samba_oof --train-dataset DUTS-TR --subset 3950 --subset-seed 0 --epochs 8 --max-hours 5.0" ;;
  7|8|9) S=$((T-7)); TAG=samba_half_samft_lora_s$S
         n=$(ls $SODSAM_OUT/samba_half/MSRA-B4K/sod | wc -l); [ "$n" = 3950 ] || { echo "samba_half maps: $n"; exit 3; }
         ARGS="--sod-model samba_half --train-dataset MSRA-B4K --epochs 8 --max-hours 5.0" ;;
  *) echo "bad task $T"; exit 2 ;;
esac
echo "T=$T S=$S TAG=$TAG ARGS=$ARGS $LORA"
$PY scripts/finetune_sam_decoder.py $ARGS $LORA --seed $S --tag $TAG --test-datasets $BENCH SOC-Val
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP3/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP3/${TAG}_boot.json
$PY scripts/dec17_nonsam.py check-run $UP3/$TAG.json $UP3/${TAG}_boot.json
df -h ~ | tail -1
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo RUN_DONE
