#!/bin/bash
#SBATCH -J sod_vstboot
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 32 --mem=110G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_vstboot_%j.log
# Dec 21: paired image bootstrap (bootstrap_ci.py, as jobs/dec14/null_ens2.sbatch for Samba) of VST++-B's paper vote
# (gc_zoom), its two null votes (nulls.sbatch) and its map: p-e p-q e-sod q-sod p-sod. CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
$PY -I scripts/bootstrap_ci.py --maps sod=$M:sod p=$M:gc_zoom e=$M:gc_null_ens2 q=$M:gc_null_perm \
    --compare p-e p-q e-sod q-sod p-sod --datasets $BENCH --tag ${M}_nulls --workers 30
cp results/bootstrap/${M}_nulls.json $UP/
echo "VSTBOOT_DONE $(TZ=UTC date +%H:%M) UTC"
