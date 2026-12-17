#!/bin/bash
#SBATCH -J sod_b18tune
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 20 --mem=80G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec18_tune_%A_%a.log
# Dec 18: the paper's vote search on the masks of the box + mask prompts: linear unary, paper pairwise, binary output,
# all 5167 tuning images (MSOD + MSRA-B1K + MSRA-B4K), 300 random settings + 2 rounds of 80, seed 0. CPU only.
#   task 0/1 samba/selfreformer P1 mask_zoom_box; task 2/3 samba/selfreformer P2 mask_zoom_logit_box
source ~/sodsam/code_dec18/jobs/dec18_box/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer samba selfreformer); SOD=${SODS[$T]}
PROMPTS=(mask_zoom_box mask_zoom_box mask_zoom_logit_box mask_zoom_logit_box); P=${PROMPTS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD prompt $P"
$PY scripts/tune2.py --sod-model $SOD --prompt $P --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $SLURM_CPUS_PER_TASK
J=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_${P}_linear_paper_binary_all.json
[ -s "$J" ] || exit 4
cp "$J" $UP/
echo "B18TUNE_DONE $(TZ=UTC date +%H:%M) UTC"
