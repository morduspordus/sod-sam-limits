#!/bin/bash
#SBATCH -J sod_nested
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_nested_%j.log
# Dec 23 (review i, major 1): nested bootstrap over the three runs of the DUTS-TR heads (out-of-fold maps), without and
# with SAM's embedding, on the five benchmarks, against the Samba map and the vote (scripts/dec23_nested_runs.py).
# Runs in code_dec18 (results/dec18_headroom there); reads output/samba_hz_oof*_s*/<benchmark>/sod. CPU only.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
PY=~/venvs/sam2/bin/python
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY -I scripts/dec23_nested_runs.py --sod samba --runs samba_hz_oof_s0 samba_hz_oof_s1 samba_hz_oof_s2 --tag oof --workers 30
$PY -I scripts/dec23_nested_runs.py --sod samba --runs samba_hz_oof_emb_s0 samba_hz_oof_emb_s1 samba_hz_oof_emb_s2 --tag oof_emb --workers 30
mkdir -p ~/sodsam/up/dec23_heldout && cp results/dec23_nested_runs/*.json ~/sodsam/up/dec23_heldout/
echo "NESTED_DONE $(TZ=UTC date +%H:%M) UTC"
