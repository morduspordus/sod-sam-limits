#!/bin/bash
#SBATCH -J sod_q12tune
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 5:59:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec20_q12tune_%A_%a.log
# Dec 20 review questions 1 and 2: the paper's vote search (tune2.py, the paper's prompt, linear unary, paper pairwise,
# binary output, all 5167 tuning images, 300 + 2 x 80 candidates, seed 0) with
#   task 0/1 samba/selfreformer: --band (pixels farther than band_w from the SOD mask's contour keep the SOD label, band_w tuned)
#   task 2/3 samba/selfreformer: --objective bf (mean boundary F-measure of the binary vote instead of F^max)
# The paper's parameters are the first candidate (--init), so the search cannot end below them on the tuning images
# (for --band the paper's vote enters at band_w = 2, its lower bound). CPU only.
source ~/sodsam/code_dec18/jobs/dec20_q/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer samba selfreformer); SOD=${SODS[$T]}
FLAGS=("--band" "--band" "--objective bf" "--objective bf"); F=${FLAGS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD flags $F"
PJ=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
[ -s $PJ ] || { echo "missing $PJ"; exit 3; }
$PY -I scripts/tune2.py --sod-model $SOD --prompt mask_zoom --unary linear --pairwise paper --output binary \
    --datasets $TUNE --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 46 --init $PJ $F
cp results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_*.json $UP/ 2>/dev/null || true
echo "Q12TUNE_DONE $(TZ=UTC date +%H:%M) UTC"
