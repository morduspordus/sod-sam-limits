#!/bin/bash
#SBATCH -J sod_ep16tune
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 20 --mem=80G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec16_eptune_%j.log
# Dec 16 (reviewer M6): the paper's vote tuned for one Samba checkpoint ($MODEL) exactly as for Samba and samba_halfA
# (half_tune.sbatch): linear unary, paper pairwise, binary output, all 5167 tuning images, 300 random settings + 2
# rounds of 80, seed 0. CPU only (20 CPUs: 32 CPUs with 80 GB were not free on the allowed nodes). Env: MODEL.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
[ -n "$MODEL" ] || { echo "set MODEL"; exit 2; }
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC: $MODEL"
$PY scripts/tune2.py --sod-model $MODEL --prompt mask_zoom --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $SLURM_CPUS_PER_TASK
J=results/tune2/${MODEL}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
[ -s "$J" ] || exit 4
mkdir -p ~/sodsam/up/dec16_epochs && cp "$J" ~/sodsam/up/dec16_epochs/
echo "EPTUNE_DONE $(TZ=UTC date +%H:%M) UTC"
