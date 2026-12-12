#!/bin/bash
#SBATCH -J sod_halfev
#SBATCH -p ALL -A vision_group --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu208,watgpu1008
#SBATCH -c 8 --mem=32G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec12_halfev_%j.log
# After half_samft.sbatch: the outline (tIoU, BF, BF precision/recall at 1/2) of the three half-model MSRA-B4K
# decoders on the benchmarks (tag p_half); dec12_outline.py runs locally on all tags.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
for s in 0 1 2; do n=$(ls $SODSAM_OUT/samba_half_samft_s$s/HKU-IS/sod 2>/dev/null | wc -l); [ "$n" -ge 4447 ] || { echo "samba_half_samft_s$s maps $n"; exit 3; }; done
$PY -I scripts/review2.py --sod-model samba --prompt mask_zoom --out-tag p_half --datasets $BENCH --workers 8 \
    --extra dec_half_s0=samba_half_samft_s0 dec_half_s1=samba_half_samft_s1 dec_half_s2=samba_half_samft_s2
mkdir -p ~/sodsam/up/dec12
tar cf ~/sodsam/up/dec12/review2_p_half_samba.tar -C results/review2 p_half
echo "HALFEV_DONE $(date +%H:%M)"
