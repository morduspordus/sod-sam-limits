#!/bin/bash
#SBATCH -J sod_ho_cpu
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_hocpu_%j.log
# Dec 23 (review i, major 2): the vote, the oracle and every rung on the held-out sets, after the check on
# DUTS-TE-Chk40 and the adapters' DUTS-TE check (scripts/dec23_heldout_eval.py). CPU only.
source ~/sodsam/code_dec23/jobs/dec23_heldout/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$RUN scripts/dec23_heldout_eval.py --workers 30
cp results/dec23_heldout/heldout.json $UP/
echo "HOCPU_DONE $(TZ=UTC date +%H:%M) UTC"
