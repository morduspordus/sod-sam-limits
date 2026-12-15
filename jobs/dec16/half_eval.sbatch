#!/bin/bash
#SBATCH -J sod_h16eval
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec16_halfeval_%j.log
# Dec 16: F^max of the map and of the vote, the gain and its paired bootstrap (bootstrap_ci.py protocol) on the five
# benchmarks for samba_halfA, the released Samba and SelfReformer, plus the intervals of the gain differences. The
# released models must reproduce Table 1 (--expect, Samba) and the paper's gc-sod intervals (--check-boot). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
T=results/tune2
H=$T/samba_halfA_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
P=$T/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
S=$T/selfreformer_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
for j in $H $P $S results/bootstrap/samba.json results/bootstrap/selfreformer.json; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
$PY -I scripts/dec16_half_eval.py --runs half=samba_halfA:$H samba=samba:$P sr=selfreformer:$S \
    --compare half-samba sr-half sr-samba \
    --check-boot samba=results/bootstrap/samba.json sr=results/bootstrap/selfreformer.json \
    --expect samba DUTS-TE 0.9312541878930554 0.9385333426733536 \
    --expect samba ECSSD 0.9650848863623969 0.9666962789054934 \
    --expect samba DUT-OMRON 0.8623071236152392 0.8663143568790934 \
    --expect samba PASCAL-S 0.894021591319582 0.8961257358021522 \
    --expect samba HKU-IS 0.9519835767448848 0.9540490873745934 \
    --workers 32 --tag half_vs_released
mkdir -p ~/sodsam/up/dec16 && cp results/dec16_half/half_vs_released.json ~/sodsam/up/dec16/
echo "HALFEVAL16_DONE $(TZ=UTC date +%H:%M) UTC"
