#!/bin/bash
#SBATCH -J d30_logit
#SBATCH -p ALL --qos=normal
#SBATCH -c 8 --mem=48G -t 9:00:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec30_logit_%j.log
# Dec 30 (CVIU review dec30a r01/r02: twice the logit of the map without the box was never tried in the vote): the
# paper's vote search (jobs/dec18_box/tune.sbatch unchanged: linear unary, paper pairwise, binary output, all 5167
# tuning images MSOD + MSRA-B1K + MSRA-B4K, 300 random settings + 2 rounds of 80, seed 0) on SAM's masks for the prompt
# mask_zoom_logit (2 L(s), the zoom-in crop, no box; masks made on Dec 3 by run_sam.py), then the vote's maps on the
# five benchmarks as gc_logit_all. CPU only. Then jobs/dec30/fair.sbatch (afterok).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
P=mask_zoom_logit
for d in MSOD MSRA-B1K MSRA-B4K $BENCH; do count_sam samba $d sam_$P 0; done
$PY -I scripts/tune2.py --sod-model samba --prompt $P --datasets MSOD MSRA-B1K MSRA-B4K --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $SLURM_CPUS_PER_TASK
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_${P}_linear_paper_binary_all.json
[ -s "$J" ] || { echo "missing $J"; exit 4; }
for d in $BENCH; do
  $PY -I scripts/save_maps.py --sod-model samba --prompt $P --name gc_logit_all --method "v2:$J" --datasets $d \
      --workers $SLURM_CPUS_PER_TASK
done
mkdir -p ~/sodsam/up/dec30
cp "$J" ~/sodsam/up/dec30/
echo "LOGIT_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
