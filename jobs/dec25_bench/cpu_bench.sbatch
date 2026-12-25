#!/bin/bash
#SBATCH -J bench_chk
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 8 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_bench_chk_%j.log
# Dec 25 (reviews dec25b r2, r3): second-protocol rungs at validation thresholds on the five benchmarks and the adapted SAMs
# against the frozen-SAM heads (scripts/dec25_bench_checks.py). CPU, code_dec18 (where the head checks' helpers live).
set -e
export CODE=code_dec18
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I scripts/dec25_bench_checks.py --thresholds ~/sodsam/code_dec23/results/dec24_heldout_holm/heldout_holm_ftune.json \
    --samft-ref ~/sodsam/code_dec9/results/samft --workers 8
mkdir -p $UP; cp results/dec25_bench_checks/bench_checks.json $UP/
echo "BENCH_CHK_DONE $(TZ=UTC date +%H:%M) UTC"
