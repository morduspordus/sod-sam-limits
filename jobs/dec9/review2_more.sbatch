#!/bin/bash
#SBATCH -J sod_r2more
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=32G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9b_r2more_%j.log
# Round-4 reviews: the outline analysis of Table 5 (review2.py) for two more strong SOD models.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
for m in vscode vstpp; do
  $PY scripts/review2.py --sod-model $m --workers 8 2> $UP/review2_$m.err
  $PY scripts/review2.py --sod-model $m --report > $UP/review2_report_$m.txt
  cp results/review2/report_$m.json results/review2/${m}_*.pkl $UP/
done
echo R2MORE_DONE
