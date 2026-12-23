#!/bin/bash
#SBATCH -J sod_degpair
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208,watgpu802
#SBATCH -c 16 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec22_degpair_%j.log
# Dec 22 (draft7 review, major 4): degraded vs control decoders, seed by seed (paired bootstrap, scripts/bootstrap_ci.py).
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
$PY -I scripts/bootstrap_ci.py --maps c0=samba_oofodd_samft_s0:sod c1=samba_oofodd_samft_s1:sod c2=samba_oofodd_samft_s2:sod \
  o0=samba_oofobj_samft_s0:sod o1=samba_oofobj_samft_s1:sod o2=samba_oofobj_samft_s2:sod \
  --compare o0-c0 o1-c1 o2-c2 --datasets $BENCH --tag dec22_degrade_pair --workers 15 || exit 4
mkdir -p $UP/degrade; cp results/bootstrap/dec22_degrade_pair.json $UP/degrade/
echo DEGPAIR_DONE
