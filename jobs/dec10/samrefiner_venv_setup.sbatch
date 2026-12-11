#!/bin/bash
#SBATCH -J sod_srfenv
#SBATCH -p ALL --qos=normal
#SBATCH -c 2 --mem=8G -t 0:20:00
#SBATCH -o /u801/oveksler/sodsam/dec10_srfenv_%j.log
# Dec 10: add SAM 2's Python dependencies (versions of the sam2 venv) to the samrefiner venv, for SAMRefiner with
# SAM 2.1 (run_refiners_tuned.py --method samrefiner21); SAM 2 itself is imported from $SAM2_ROOT. CPU only.
set -e
ENV=~/venvs/samrefiner
VIRTUAL_ENV=$ENV ~/.local/bin/uv pip install -q hydra-core==1.3.8 iopath==0.1.10
cd ~/sodsam/sam2_repo
$ENV/bin/python -c "
import sys; sys.path.insert(0, '.')
import torch, hydra, iopath
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
print('torch', torch.__version__, 'sam2 import ok')"
echo SRFENV_DONE
