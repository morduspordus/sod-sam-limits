#!/bin/bash
#SBATCH -J d27_vstprep
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=16G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_vstprep_%j.log
# Dec 27 (reviews dec27 r3 M2): VST++-T's training sets on Samba's DUTS-TR halves (scripts/vstt_prep.py). CPU only.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I scripts/vstt_prep.py
echo "VSTT_PREP_JOB_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
