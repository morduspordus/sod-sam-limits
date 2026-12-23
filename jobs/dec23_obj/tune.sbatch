#!/bin/bash
#SBATCH -J sod_obj_tune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 5:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_objtune_%j.log
# Dec 23: the paper's vote search on samba_obj's mask_zoom masks, exactly the search of the paper's votes (linear
# unary, paper pairwise, binary output, all 5167 tuning images, 300 random settings + 2 rounds of 80, seed 0). CPU only.
source ~/sodsam/code_dec18/jobs/dec23_obj/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
J=$(tune_json $SOD)
[ -e "$J" ] && { echo "exists $J (not overwritten)"; exit 3; }
$PY scripts/tune2.py --sod-model $SOD --prompt $P --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $SLURM_CPUS_PER_TASK
[ -s "$J" ] || { echo "missing $J"; exit 4; }
cp "$J" $UP/
echo "OBJTUNE_DONE $(TZ=UTC date +%H:%M) UTC"
