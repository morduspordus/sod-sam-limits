#!/bin/bash
#SBATCH -J sod_b18r2
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 8 --mem=32G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec18_r2_%A_%a.log
# Dec 18: review2.py records (results/review2/<tag>/, never the paper's records) for the outline (dec18_outline.py)
# on the benchmarks and MSOD + MSRA-B1K (thresholds chosen there). CPU only.
#   task 0/1 samba/selfreformer, the paper's prompt (tag p18): rerun of the paper's records, compared locally with tag p
#   task 2/3 samba/selfreformer, P1 mask_zoom_box (tag box)
#   task 4/5 samba/selfreformer, P2 mask_zoom_logit_box (tag logit_box)
source ~/sodsam/code_dec18/jobs/dec18_box/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer samba selfreformer samba selfreformer); SOD=${SODS[$T]}
PROMPTS=(mask_zoom mask_zoom mask_zoom_box mask_zoom_box mask_zoom_logit_box mask_zoom_logit_box); P=${PROMPTS[$T]}
TAGS=(p18 p18 box box logit_box logit_box); TAG=${TAGS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD prompt $P tag $TAG"
$PY -I scripts/review2.py --sod-model $SOD --prompt $P --out-tag $TAG --datasets $BENCH MSOD MSRA-B1K --workers 8
(cd results/review2 && tar cf $UP/review2_${TAG}_${SOD}.tar $TAG/${SOD}_*.pkl)
ls -la $UP/review2_${TAG}_${SOD}.tar
echo "B18R2_DONE $(TZ=UTC date +%H:%M) UTC"
