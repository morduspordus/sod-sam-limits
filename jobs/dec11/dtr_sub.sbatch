#!/bin/bash
#SBATCH -J sod_dtrsub
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:55:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec11_dtrsub_%A_%a.log
# Dec 11 reviews (TVC W2, TPAMI W3): is the out-of-fold DUTS-TR decoder's gain a matter of training-set size? The
# decoder trained exactly as the out-of-fold run (Table S17: samba_oof maps, 8 epochs, lr 3e-5, validation on MSOD +
# MSRA-B1K), but on a fixed random 3950-image subset of DUTS-TR (subset seed 0), the size of MSRA-B4K, so data
# size and number of steps equal those of the MSRA-B4K decoder. Training seeds 0/1/2 = tasks 0/1/2. Tested on the
# benchmarks + SOC-Val and bootstrapped against the Samba map, as samft_seeds_eval.sbatch.
# SMOKE=1: 48 images, 1 epoch, test ECSSD, _smoke tags.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
S=$SLURM_ARRAY_TASK_ID
TAG=samba_oof_sub3950_s$S; ARGS="--epochs 8 --subset 3950"; TESTS="$BENCH SOC-Val"
if [ "$SMOKE" = 1 ]; then TAG=${TAG}_smoke; ARGS="--epochs 1 --subset 48"; TESTS=ECSSD; fi
echo "S=$S TAG=$TAG ARGS=$ARGS TESTS=$TESTS"
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR $ARGS --seed $S --tag $TAG \
    --max-hours 1.3 --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/dec11
cp results/samft/$TAG.json ~/sodsam/up/dec11/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $TESTS --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json ~/sodsam/up/dec11/${TAG}_boot.json
echo DTRSUB_DONE
