#!/bin/bash
#SBATCH -J sod_p2m_tune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 5:59:00
#SBATCH --array=0-4
#SBATCH -o /u801/oveksler/sodsam/dec21_p2tune_%A_%a.log
# Dec 21: the paper's vote search on the P2 masks of the five other SOD models, exactly the Dec 18 search for Samba and
# SelfReformer (jobs/dec18_box/tune.sbatch): linear unary, paper pairwise, binary output, all 5167 tuning images,
# 300 random settings + 2 rounds of 80, seed 0. CPU only.  task 0-4 mdsam vscode vstpp u2net u2netp
source ~/sodsam/code_dec18/jobs/dec21_p2/common.sh
export CUDA_VISIBLE_DEVICES=-1
SOD=${NEW[$SLURM_ARRAY_TASK_ID]}
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
J=$(tune_json $SOD)
[ -e "$J" ] && { echo "exists $J (not overwritten)"; exit 3; }
$PY scripts/tune2.py --sod-model $SOD --prompt $P2 --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $SLURM_CPUS_PER_TASK
[ -s "$J" ] || { echo "missing $J"; exit 4; }
cp "$J" $UP/
echo "P2MTUNE_DONE $(TZ=UTC date +%H:%M) UTC"
