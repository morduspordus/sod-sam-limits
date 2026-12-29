#!/bin/bash
#SBATCH -J d29_encev
#SBATCH -p ALL --qos=normal -c 8 --mem=48G -t 4:00:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec29_encev_%j.log
# Dec 29: scripts/dec29_encoder.py; the seeds are the job's arguments. "sbatch encoder_eval.sbatch 0 1 2" checks the
# code against rungs_dec27b.json (the paper's three runs); "... 0 1 2 3 4 5 6 7" gives the eight-run comparison and the
# verdict of the rule fixed in the script's docstring.
set -e
SEEDS="$*"
[ -n "$SEEDS" ] || { echo "give the seeds as arguments"; exit 2; }
source ~/sodsam/code_dec26/jobs/dec26/common.sh
OUT=results/dec29/encoder_s$(echo $SEEDS | wc -w).json
$RUN scripts/dec29_encoder.py --seeds $SEEDS --workers 8 --out $OUT
mkdir -p ~/sodsam/up/dec29
cp $OUT ~/sodsam/up/dec29/
echo "ENCEV_DONE $OUT $(TZ=UTC date '+%m-%d %H:%M') UTC"
