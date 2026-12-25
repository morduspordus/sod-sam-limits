#!/bin/bash
#SBATCH -J dose_dry
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -a 0-1
#SBATCH -o /u801/oveksler/sodsam/dec24_dosedry_%A_%a.log
# Dec 24 (review dec24e M5): dry run of the dose-response degradation (scripts/dec24_dose_degrade.py) at several
# fractions of the Samba-to-SelfReformer gap; task 0 SAM's automatic masks, task 1 colour regions. Writes nothing.
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
SRCS=(sam color); SRC=${SRCS[$SLURM_ARRAY_TASK_ID]}
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SRC=$SRC"
$PY -I scripts/dec24_dose_degrade.py --workers 30 --source $SRC --dry --frac 0.5 1.0 1.5 2.0 2.5 3.0
echo "DOSEDRY_DONE $(TZ=UTC date +%H:%M) UTC"
