#!/bin/bash
#SBATCH -J sod_obj_eval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_objeval_%j.log
# Dec 23: the vote and the oracle of samba_obj on the five benchmarks (scripts/dec23_obj_eval.py). CPU only.
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
J=$(tune_json $SOD)
for f in "$J" results/dec18_headroom/headroom.json results/dec23_degrade_samba/degrade.json; do
  [ -s "$f" ] || { echo "missing $f"; exit 3; }; done
$PY -I scripts/dec23_obj_eval.py --sod-model $SOD --tune-json "$J" --workers 30
cp results/dec23_degrade_samba/eval_$SOD.json $UP/
echo "OBJEVAL_DONE $(TZ=UTC date +%H:%M) UTC"
