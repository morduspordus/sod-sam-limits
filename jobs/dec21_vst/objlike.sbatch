#!/bin/bash
#SBATCH -J sod_objlike
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208,watgpu802
#SBATCH -c 16 --mem=48G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec22_objlike_%j.log
# Dec 22 (draft7 review, major 4): out-of-fold maps of DUTS-TR with object-like errors (scripts/dec22_degrade_objlike.py).
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
n=$(ls ~/sodsam/output/sam_auto_loose/DUTS-TR | wc -l); echo "automatic masks: $n"
$PY -I scripts/dec22_degrade_objlike.py --workers 15 || exit 4
mkdir -p $UP/degrade; cp results/dec22_degrade/objlike.json results/dec22_degrade/prep.json $UP/degrade/
echo "OBJLIKE_DONE"
