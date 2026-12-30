#!/bin/bash
#SBATCH -J d30_fair
#SBATCH -p ALL --qos=normal
#SBATCH -c 8 --mem=32G -t 2:00:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec30_fair_%j.log
# Dec 30 (CVIU review dec30a): the refiners from Samba's mask at its validation threshold and the prompt-encoding votes,
# rescored at validation thresholds against the Samba map and the paper's vote (scripts/dec30_fair.py). CPU only.
# EXTRA="gc_logit_all" once jobs/dec30/logit_tune.sbatch has written that vote's maps.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I scripts/dec30_fair.py --workers $SLURM_CPUS_PER_TASK --out results/dec30/fair${EXTRA:+_logit}.json \
    ${EXTRA:+--extra $EXTRA}
mkdir -p ~/sodsam/up/dec30
cp results/dec30/fair${EXTRA:+_logit}.json ~/sodsam/up/dec30/
echo "FAIR_JOB_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
