#!/bin/bash
#SBATCH -J seeds34_dev
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 1:15:00
#SBATCH -a 3-4
#SBATCH -o /u801/oveksler/sodsam/dec24_seeds_dev_%A_%a.log
# Dec 24: the benchmarks for the DUTS-TR decoder seeds 3/4 from the saved selected state, exactly as
# dec10/samft_seeds_eval.sbatch (--eval-only).
set -e
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
S=$SLURM_ARRAY_TASK_ID; TAG=samba_oof_samft_s$S; TESTS="$BENCH"
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 3; }
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --tag $TAG --eval-only --test-datasets $TESTS
mkdir -p ~/sodsam/up/dec24_seeds && cp results/samft/$TAG.json ~/sodsam/up/dec24_seeds/
echo "SEEDSDEV_DONE $(TZ=UTC date +%H:%M) UTC"
