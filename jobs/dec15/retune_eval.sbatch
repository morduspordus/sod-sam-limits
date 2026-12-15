#!/bin/bash
#SBATCH -J sod_rteval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH --array=0-4
#SBATCH -o /u801/oveksler/sodsam/dec15_rteval_%A_%a.log
# Dec 15: the paper's vote and the 20 re-tuned votes (retune.sbatch) on one benchmark per task; per-image F curves,
# re-tuned spread, image bootstrap and nested bootstrap (scripts/dec15_retune_eval.py). The Samba map and the paper's
# vote must reproduce the F^max of Table 1 (--expect). Uses the re-tuned runs that finished (two timed out on slow nodes). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
DS=(DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS); D=${DS[$SLURM_ARRAY_TASK_ID]}
EXP=("0.9312541878930554 0.9385333426733536" "0.9650848863623969 0.9666962789054934" "0.8623071236152392 0.8663143568790934" "0.894021591319582 0.8961257358021522" "0.9519835767448848 0.9540490873745934")
P=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
R=""
for K in $(seq 1 20); do F=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_seed${K}_rs${K}.json; [ -f "$F" ] && R="$R $F"; done
echo "re-tuned votes: $(echo $R | wc -w)"
$PY scripts/dec15_retune_eval.py --dataset $D --params $P $R --expect ${EXP[$SLURM_ARRAY_TASK_ID]} --workers 32
mkdir -p ~/sodsam/up/dec15 && cp results/dec15_retune/$D.json ~/sodsam/up/dec15/
echo RTEVAL_DONE
