#!/bin/bash
#SBATCH -J sod_bonf
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 24 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_bonf_%j.log
# Dec 21 (CVIU review, major 5): the "SAM - these" intervals of Table 4 (vote with SAM's masks minus the vote with three
# other SOD models' maps) with a Bonferroni correction over the five benchmarks (99% percentile intervals,
# bootstrap_ci.py --alpha 0.01), for Samba (gc_zoom - gc_null_ens2) and VST++-B (after nulls.sbatch). The 95% run for
# Samba must reproduce Table S8 (same resamples: one rng(0) over the benchmarks in order, as jobs/dec14/null_ens2.sbatch).
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
grep -q "alpha" scripts/bootstrap_ci.py || { echo "old code"; exit 4; }
for A in 0.05 0.01; do
  $PY -I scripts/bootstrap_ci.py --maps p=samba:gc_zoom f=samba:gc_null_ens2 --compare p-f --datasets $BENCH \
      --tag samba_nulls_a$A --alpha $A --workers 22
  $PY -I scripts/bootstrap_ci.py --maps p=vstpp:gc_zoom e=vstpp:gc_null_ens2 --compare p-e --datasets $BENCH \
      --tag vstpp_nulls_a$A --alpha $A --workers 22
  cp results/bootstrap/samba_nulls_a$A.json results/bootstrap/vstpp_nulls_a$A.json $UP/
done
echo "BONF_DONE $(TZ=UTC date +%H:%M) UTC"
