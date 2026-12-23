#!/bin/bash
#SBATCH -J sod_samftreachs
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208,watgpu802
#SBATCH -c 16 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec22_samftreachs_%j.log
# Dec 22 (draft7 review): share of the box-prompt adapted decoders' pixels outside Samba's mask
# (scripts/dec22_samft_reach.py). CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
mkdir -p results/dec22_samft_p2; for f in $UP/samft_p2/*_s[12]_boot.json; do cp -n $f results/dec22_samft_p2/; done
$PY -I scripts/dec22_samft_reach.py --workers 15 --tags samba_samft_p2_s1 samba_samft_p2_s2 samba_oof_samft_p2_s1 samba_oof_samft_p2_s2 samba_oof_samft_lora_p2_s1 samba_oof_samft_lora_p2_s2 --out samft_reach_seeds.json
cp results/dec22_samft_reach/samft_reach_seeds.json $UP/
echo "SAMFTREACHS_DONE"
