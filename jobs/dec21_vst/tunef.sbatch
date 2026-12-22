#!/bin/bash
#SBATCH -J sod_tunef
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 16 --mem=48G -t 1:59:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec21_tunef_%A_%a.log
# Dec 21 (CVIU review item 26): F^max of the SOD map and SAM's most confident mask on the tuning images, for the three
# SOD models run on the cluster (scripts/dec21_tune_f.py), checked on ECSSD against ~/sodc/up/eval_partc_<m>.json. CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
MS=(mdsam vscode vstpp); M2=${MS[$SLURM_ARRAY_TASK_ID]}
$PY -I scripts/dec21_tune_f.py --sod-model $M2 --check --ref-eval ~/sodc/up/eval_partc_$M2.json --workers 15
cp results/dec21_tunef/$M2.json $UP/
echo "TUNEF_DONE"
