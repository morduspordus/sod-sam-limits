#!/bin/bash
#SBATCH -J sod_f17tune
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 20 --mem=80G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec17_floattune_%j.log
# Dec 17 (CVIU reviews, 8-bit saturation): the paper's vote for Samba retuned with its logit taken from the float maps
# (tune2.py --sod-float, clipped at 1e-6 instead of 1/255), SAM's masks unchanged (prompted with the 8-bit map). Same
# model and search as the paper (linear unary, paper pairwise, binary output, all 5167 tuning images, 300 random
# settings + 2 rounds of 80, seed 0). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
for d in $TUNE; do
  n=$(ls $SODSAM_OUT/samba_float/$d/ | wc -l); echo "$d float maps $n"
done
$PY scripts/tune2.py --sod-model samba --prompt mask_zoom --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $SLURM_CPUS_PER_TASK \
    --sod-float $SODSAM_OUT/samba_float --float-eps 1e-6
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_float1e-06.json
[ -s "$J" ] || exit 4
mkdir -p ~/sodsam/up/dec17_float && cp "$J" ~/sodsam/up/dec17_float/
echo "FLOATTUNE_DONE $(TZ=UTC date +%H:%M) UTC"
