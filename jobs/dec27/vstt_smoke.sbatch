#!/bin/bash
#SBATCH -J d27_vstsmoke
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu1109
#SBATCH -c 8 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_vstsmoke_%j.log
# Dec 27 (reviews dec27 r3 M2): smoke of the VST++-T pipeline before the long runs: 100 steps on half A
# (scripts/vstt_train.py: stubs, spawned process, Swin-T load check, checkpoint), then scripts/vstt_infer.py with that
# checkpoint on ECSSD (SOD model vstt_smoke) and its F^max (meaningless after 100 steps, only that it runs and is valid).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
VPY=~/venvs/sodc/bin/python
R=~/sodc/vstt/run_smoke_$SLURM_JOB_ID
$VPY -I scripts/vstt_train.py --set A --out $R --seed 0 --train-steps 100 --port $((29600 + SLURM_JOB_ID % 300))
$VPY scripts/dec24_thur_run.py scripts/vstt_infer.py --ckpt $R/RGB_VST.pth --name vstt_smoke_$SLURM_JOB_ID --datasets ECSSD
$PY -I -c "
import sys; sys.path.insert(0, '.')
import numpy as np
from sodsam import data, metrics
ids = data.list_ids('ECSSD')
c = np.mean([metrics.f_curve(data.read_png(data.run_dir('vstt_smoke_$SLURM_JOB_ID', 'ECSSD', 'sod') / f'{i}.png'), data.load_gt('ECSSD', i)) for i in ids], 0)
print('smoke ECSSD F^max', c.max(), 'n', len(ids))"
echo "VSTT_SMOKE_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
