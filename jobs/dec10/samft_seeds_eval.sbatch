#!/bin/bash
#SBATCH -J sod_ftsev
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:15:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec10_ftsev_%A_%a.log
# Dec 10 reviews: benchmarks + SOC-Val for the out-of-fold DUTS-TR decoder seeds 1/2 (samft_seeds.sbatch tasks
# 2/3), from the saved selected state (--eval-only, as oof_samft_eval.sbatch did for seed 0), then the bootstrap.
# Submit with --dependency=afterok:<the samft_seeds job of --array=2-3 only> (whole array). SMOKE=1: ECSSD only, _smoke tags.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
S=$(( SLURM_ARRAY_TASK_ID + 1 ))
TAG=samba_oof_samft_s$S; TESTS="$BENCH SOC-Val"
if [ "$SMOKE" = 1 ]; then TAG=${TAG}_smoke; TESTS=ECSSD; fi
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 3; }
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --tag $TAG --eval-only \
    --test-datasets $TESTS
mkdir -p $UP/dec10
cp results/samft/$TAG.json $UP/dec10/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $TESTS --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/dec10/${TAG}_boot.json
echo FTSEV_DONE
