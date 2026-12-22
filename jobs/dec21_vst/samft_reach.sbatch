#!/bin/bash
#SBATCH -J sod_samftreach
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208,watgpu802
#SBATCH -c 16 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec22_samftreach_%j.log
# Dec 22 (draft7 review): share of the box-prompt adapted decoders' pixels outside Samba's mask
# (scripts/dec22_samft_reach.py). CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
$PY -I scripts/dec22_samft_reach.py --workers 15
cp results/dec22_samft_reach/samft_reach.json $UP/
echo "SAMFTREACH_DONE"
