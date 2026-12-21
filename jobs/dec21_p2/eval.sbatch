#!/bin/bash
#SBATCH -J sod_p2m_eval
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH --array=0-6
#SBATCH -o /u801/oveksler/sodsam/dec21_p2eval_%A_%a.log
# Dec 21: the P2 vote and the P2 per-image oracle on the five benchmarks for the seven SOD models
# (scripts/dec21_p2_models.py). Checks to 1e-9: the SOD map against results/dec18_headroom/headroom.json, and for Samba
# and SelfReformer the vote, SAM's most confident mask and the oracle against results/dec20_p2/<sod>.json. CPU only.
#   task 0-6 mdsam vscode vstpp u2net u2netp samba selfreformer
source ~/sodsam/code_dec18/jobs/dec21_p2/common.sh
export CUDA_VISIBLE_DEVICES=-1
SOD=${ALL7[$SLURM_ARRAY_TASK_ID]}
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
J=$(tune_json $SOD)
for f in "$J" results/dec18_headroom/headroom.json; do [ -s "$f" ] || { echo "missing $f"; exit 3; }; done
case $SOD in samba|selfreformer) [ -s results/dec20_p2/$SOD.json ] || { echo "missing results/dec20_p2/$SOD.json"; exit 3; } ;; esac
$PY -I scripts/dec21_p2_models.py --sod-model $SOD --tune-json "$J" --workers 30
[ -s results/dec21_p2/models_$SOD.json ] || { echo "missing models_$SOD.json"; exit 4; }
cp results/dec21_p2/models_$SOD.json $UP/
echo "P2MEVAL_DONE $(TZ=UTC date +%H:%M) UTC"
