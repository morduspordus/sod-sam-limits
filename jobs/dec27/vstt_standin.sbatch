#!/bin/bash
#SBATCH -J d27_vststand
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=24G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_vststand_%j.log
# Dec 27 (reviews dec27 r3 M2): VST++-T's map as the stand-in of SAM's masks (scripts/vstt_standin.py), with F^max of
# VST++-T and Samba on every set as a sanity check. CPU only.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/vstt_standin.py --workers 8 --datasets DUTS-TR $VAL $BENCH SOC-Val $HELD
echo "VSTT_STANDIN_JOB_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
