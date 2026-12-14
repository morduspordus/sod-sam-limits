#!/bin/bash
#SBATCH -J sod_colboot
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=64G -t 1:00:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec14_colboot_%A_%a.log
# Dec 14: the SAM-free control, paired. The SOD map + color cut (col_fcolor) against the same cut without color
# (col_fplain): what color adds without SAM. Task 0 samba, 1 selfreformer. Submit after color_eval (afterok). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
SODS=(samba selfreformer); SOD=${SODS[$SLURM_ARRAY_TASK_ID]}
$PY scripts/bootstrap_ci.py --maps f=$SOD:col_fcolor q=$SOD:col_fplain --compare f-q --datasets $BENCH \
    --tag col_fcolor_vs_fplain_$SOD --workers 32
mkdir -p ~/sodsam/up/dec14
cp results/bootstrap/col_fcolor_vs_fplain_$SOD.json ~/sodsam/up/dec14/
echo COLBOOT_DONE
