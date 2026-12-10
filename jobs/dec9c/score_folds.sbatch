#!/bin/bash
#SBATCH -J sod_scfold
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=16G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_scfold_%j.log
# Experiment 1: the retrained fold models' own F^max on the benchmarks (scripts/score_folds.py).
set -e
export SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output
cd ~/sodsam/code_dec9
~/venvs/sam2/bin/python scripts/score_folds.py --root ~/samba/preds_oof --workers 4
mkdir -p ~/sodsam/up/dec9/oof && cp results/dec9c/oof/fold_models.json ~/sodsam/up/dec9/oof/
echo SCFOLD_DONE
