#!/bin/bash
#SBATCH -J sod_hrpmean
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec11b_hrpmean_%j.log
# Dec 11b reviews (TPAMI W3): SAM's probability maps on the high-resolution test sets. Queued as twins (user, Dec 11):
#   sbatch -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" jobs/dec11b/hr_pmean.sbatch
#   sbatch -p ALL -A vision_group --qos=normal --gres=gpu:1 jobs/dec11b/hr_pmean.sbatch
# The first to start takes the lock (mkdir) and cancels the other; a twin that finds the lock owned by another job
# exits 1. Step 1 (GPU): run_sam.py writes masks + probabilities to sam_mask_zoom_p (the cached sam_mask_zoom masks
# behind Table S56 are untouched). Step 2 (CPU, same job): hr_pmean.py --run scores every image.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
L=~/sodsam/output/.twin_sod_hrpmean
if mkdir $L 2>/dev/null; then echo $SLURM_JOB_ID > $L/id
else owner=$(cat $L/id 2>/dev/null); [ "$owner" = "$SLURM_JOB_ID" ] || { echo "twin job $owner owns the lock, exiting"; exit 1; }; fi
squeue -u oveksler -h -n sod_hrpmean -o %i | grep -vx "$SLURM_JOB_ID" | xargs -r scancel
echo "job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION host $(hostname) $(date +%H:%M)"
gpu_check
grep -q "def report" scripts/hr_pmean.py || { echo "hr_pmean.py missing (NFS lag?)"; exit 4; }
run() {  # model, datasets...
  M=$1; shift
  $PY scripts/run_sam.py --sod-model $M --prompt mask_zoom --suffix _p --save-probs --datasets "$@"
  $PY -I scripts/hr_pmean.py --run --sod-model $M --datasets "$@" --workers 8
}
run birefnet DIS-VD-1k DIS-TE1-1k DIS-TE2-1k DIS-TE3-1k DIS-TE4-1k HRSOD-TE-1k UHRSD-TE-1k
run isnet DIS-VD-1k DIS-TE1-1k DIS-TE2-1k DIS-TE3-1k DIS-TE4-1k
run pgnet HRSOD-TE-1k UHRSD-TE-1k
mkdir -p ~/sodsam/up/dec11b
cp results/hr_pmean/*.pkl ~/sodsam/up/dec11b/
echo "HRPMEAN_DONE $(date +%H:%M)"
