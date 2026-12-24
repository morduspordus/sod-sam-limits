#!/bin/bash
#SBATCH -J sod_cpsp_evs
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_cpspevs_%j.log
# Dec 23 (review l, major 6): the soft-input retrained CascadePSP against the Samba map (and the vote on the five benchmarks), with
# the run variation nested, on the five benchmarks and the two held-out sets (scripts/dec23_nested_runs.py). CPU only.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
PY=~/venvs/sam2/bin/python
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
SETS="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS HRSOD-TE-1k UHRSD-TE-1k"
$PY -I scripts/dec23_nested_runs.py --sod samba --runs cpsp_soft_oof_s0 cpsp_soft_oof_s1 cpsp_soft_oof_s2 --tag cpsp_soft_oof --datasets $SETS --workers 30
$PY -I scripts/dec23_cpsp_input_check.py --runs cpsp_oof_s0 cpsp_oof_s1 cpsp_oof_s2 cpsp_ft_oof_s0 cpsp_soft_oof_s0 cpsp_soft_oof_s1 cpsp_soft_oof_s2 --workers 30
cp results/dec23_cpsp/input_check.json ~/sodsam/up/dec23_cpsp/ 2>/dev/null || mkdir -p ~/sodsam/up/dec23_cpsp
mkdir -p ~/sodsam/up/dec23_cpsp && cp results/dec23_nested_runs/cpsp_*.json ~/sodsam/up/dec23_cpsp/
echo "CPSPEV_DONE $(TZ=UTC date +%H:%M) UTC"
