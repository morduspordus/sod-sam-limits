#!/bin/bash
#SBATCH -J sod_vstrte
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 32 --mem=110G -t 1:59:00
#SBATCH --array=0-4
#SBATCH -o /u801/oveksler/sodsam/dec21_vstrte_%A_%a.log
# Dec 21: VST++-B's paper vote and its re-tuned votes (retune.sbatch, those that finished) on one benchmark per task,
# with the image and the nested bootstrap (scripts/dec15_retune_eval.py --sod-model vstpp). The VST++-B map and the
# paper's vote must reproduce results/dec18_headroom/headroom.json (sod, vote) to 1e-9 (--expect). CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
DS=(DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS); D=${DS[$SLURM_ARRAY_TASK_ID]}
EXP=("0.9184156286583417 0.9283249107658106" "0.9617923520173821 0.9662286503173675" "0.831573874281124 0.8365925701809173" "0.895308868011664 0.8986930474902356" "0.9499226761926484 0.9537156922670176")
R=""
for K in $(seq 1 20); do F=results/tune2/${M}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_seed${K}_rs${K}.json; [ -s "$F" ] && R="$R $F"; done
echo "re-tuned votes: $(echo $R | wc -w)"
[ $(echo $R | wc -w) -ge 18 ] || { echo "fewer than 18 re-tuned votes"; exit 4; }
$PY -I scripts/dec15_retune_eval.py --sod-model $M --dataset $D --params $PAPER $R --expect ${EXP[$SLURM_ARRAY_TASK_ID]} --workers 30
cp results/dec15_retune/${M}_$D.json $UP/
echo "VSTRTE_DONE $(TZ=UTC date +%H:%M) UTC"
