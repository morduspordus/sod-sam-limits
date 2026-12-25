#!/bin/bash
#SBATCH -J dose_eval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_doseeval_%j.log
# Dec 24 (review dec24e M5): the vote and the oracle of a dose level (scripts/dec24_dose_eval.py). CPU only.
set -e
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
J=$(tune_json $SOD)
for f in "$J" results/dec24_dose/degrade_$SOD.json; do [ -s "$f" ] || { echo "missing $f"; exit 3; }; done
$PY -I scripts/dec24_dose_eval.py --sod-model $SOD --tune-json "$J" --workers 30
mkdir -p ~/sodsam/up/dec24_dose && cp results/dec24_dose/eval_$SOD.json ~/sodsam/up/dec24_dose/
echo "DOSEEVAL_DONE $(TZ=UTC date +%H:%M) UTC"
