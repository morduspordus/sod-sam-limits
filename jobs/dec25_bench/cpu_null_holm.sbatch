#!/bin/bash
#SBATCH -J null_holm10k
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 8 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_null_holm_%j.log
# Dec 25 (reviews dec25b r2, r5): (1) the null vote with SAM's masks of another image on the held-out sets
# (scripts/dec25_heldout_null.py; its tune json copied from code_dec9 as a new file); (2) the held-out Holm family with
# 10000 resamples under F^max, at validation thresholds, and at one half (outputs *_b10000.json). CPU, code_dec23.
set -e
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_null_perm_linear_paper_binary_all.json
[ -e $T ] || cp ~/sodsam/code_dec9/$T $T
cmp $T ~/sodsam/code_dec9/$T
$RUN scripts/make_null_prompts.py --sod-model samba --kind perm --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K
$RUN scripts/dec25_heldout_null.py --workers 8
for m in fmax ftune f05; do
  $RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers 8 --measure $m --b 10000
done
mkdir -p $UP; cp results/dec25_heldout_null/heldout_null.json results/dec24_heldout_holm/*_b10000.json $UP/
echo "NULL_HOLM_DONE $(TZ=UTC date +%H:%M) UTC"
