#!/bin/bash
#SBATCH -J d30_dsubev
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu1109,watgpu1209
#SBATCH -c 8 --mem=48G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec30_dsubev_%j.log
# Dec 30 night (CVIU review dec30b r01, M2): the THUR15K follow-up runs (epoch selected on 600 THUR15K images) against
# the symmetric DUTS-TR control runs (jobs/dec30/duts_sub.sbatch, epoch selected on 600 DUTS-TR images, same training
# size), scripts/dec30_thurcv_eval.py --duts-sub. First reruns the stored analysis (default groups) and requires output
# equal to results/dec30/thurcv_v.json (regression check of the edited script). CPU only. Never overwrites a result.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
R="$PY -I scripts/dec30_thur_cv.py scripts/dec30_thurcv_eval.py --workers $SLURM_CPUS_PER_TASK --thur-fold-suffix v"
for s in 0 1 2; do for m in dec lora; do
  [ -s results/samft/samba_dsub_${m}_s$s.json ] || { echo "missing samba_dsub_${m}_s$s"; exit 4; }; done; done
mkdir -p results/dec30_iidcheck2
$R --out results/dec30_iidcheck2/thurcv_v.json
cmp results/dec30_iidcheck2/thurcv_v.json results/dec30/thurcv_v.json || { echo "IID_MISMATCH thurcv_v"; exit 4; }
echo "BYTES_IDENTICAL thurcv_v"
out=results/dec30/thurcv_v_dsub.json
[ -e $out ] && { echo "exists $out"; exit 4; }
$R --duts-sub --out $out
mkdir -p ~/sodsam/up/dec30; cp $out ~/sodsam/up/dec30/
echo "DSUBEV_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
