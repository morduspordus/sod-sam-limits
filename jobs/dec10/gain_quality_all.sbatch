#!/bin/bash
#SBATCH -J sod_gvq
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=64G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec10_gvq_%j.log
# Dec 10 reviews (IJCV W5): per-image vote gain against per-image SOD quality, seven SOD models, five benchmarks.
# CPU only (ALL partition). SMOKE=1: ECSSD, 60 images, 20 resamples.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
if [ "$SMOKE" = 1 ]; then A="--datasets ECSSD --limit 60 --b 20 --tag smoke_gvq"; else A="--tag gain_vs_quality"; fi
$PY scripts/gain_vs_quality.py --workers 30 $A
mkdir -p $UP/dec10
cp results/dec10/$( [ "$SMOKE" = 1 ] && echo smoke_gvq || echo gain_vs_quality ).json $UP/dec10/
echo GVQ_DONE
