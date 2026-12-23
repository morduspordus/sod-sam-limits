#!/bin/bash
#SBATCH -J sod_degprep
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208,watgpu802
#SBATCH -c 16 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec22_degprep_%j.log
# Dec 22: F^max of fold A early-epoch out-of-fold maps on the odd half of DUTS-TR vs the target (scripts/dec22_degrade_prep.py). CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
$PY -I scripts/dec22_degrade_prep.py --epochs 2 3 5 --workers 15
cp results/dec22_degrade/prep.json $UP/
echo "DEGPREP_DONE"
