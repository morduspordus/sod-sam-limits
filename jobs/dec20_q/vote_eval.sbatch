#!/bin/bash
#SBATCH -J sod_q12eval
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec20_q12eval_%A_%a.log
# Dec 20 review questions 1 and 2: the band vote and the BF-tuned vote against the paper's vote and the SOD map on the five
# benchmarks (scripts/dec20_vote_variants.py: F^max, trimap IoU, BF, paired bootstrap). Checks against the stored votes,
# results/dec18_headroom/headroom.json and the review2 records (uploaded from the local repo). task 0/1 samba/selfreformer.
source ~/sodsam/code_dec18/jobs/dec20_q/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer); SOD=${SODS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
J=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all
for j in ${J}_band.json ${J}_objbf.json; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
$PY -I scripts/dec20_vote_variants.py --sod-model $SOD --variant band=${J}_band.json bf=${J}_objbf.json --workers 32
cp results/dec20_vote_variants/$SOD.json $UP/vote_variants_$SOD.json
echo "Q12EVAL_DONE $(TZ=UTC date +%H:%M) UTC"
