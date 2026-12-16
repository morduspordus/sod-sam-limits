#!/bin/bash
#SBATCH -J sod_crf16s
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 64 --mem=64G -t 20:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16_crfs_%j.log
# Dec 16 (CVIU review): dense CRF tuned by the vote's search (300 random + 2 rounds of 80, shrink 0.3, seed 0) on the
# 5167 tuning images, then benchmark F^max and paired bootstrap against the SOD map, the vote and the old CRF.
# Resumable after a requeue (results/dec16_crf/<sod>_search_log.jsonl). CPU only. Env: MODEL.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
PY=~/venvs/iseg/bin/python
[ -n "$MODEL" ] || { echo "set MODEL"; exit 2; }
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC: $MODEL"
$PY -I scripts/dec16_crf_search.py search --sod-model $MODEL --workers 64 --chunks 16
$PY -I scripts/dec16_crf_search.py eval --sod-model $MODEL --workers 64
mkdir -p ~/sodsam/up/dec16_crf && cp results/dec16_crf/${MODEL}_search.json results/dec16_crf/${MODEL}_eval.json \
    results/dec16_crf/${MODEL}_search_log.jsonl ~/sodsam/up/dec16_crf/
echo "CRFS_DONE $(TZ=UTC date +%H:%M) UTC"
