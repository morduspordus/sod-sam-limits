#!/bin/bash
#SBATCH -J sod_reft
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=24G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec10_reft_%A_%a.log
# Dec 10 reviews (TVC W4): CascadePSP / SAMRefiner (SAM ViT-H) / SAMRefiner with SAM 2.1 from the SOD map binarized
# at the threshold tuned on MSOD + MSRA-B1K (scripts/run_refiners_tuned.py). Each array task is one shard of the ids
# of every dataset; every task stops itself before 1.75 h (exit 5) and a resubmission resumes (existing maps kept).
# Set before sbatch (no --export): METHOD=cascadepsp|samrefiner|samrefiner21 SOD=samba|selfreformer THR=old|tuned
#   NSH=<shards> [DSETS="..."] [LIMIT=n]. ADA6000 only: the samrefiner venv's FastGeodis is built for sm_89.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
DSETS=${DSETS:-$BENCH}
LIM=""; [ -n "$LIMIT" ] && LIM="--limit $LIMIT"
REPO=~/sodsam/samrefiner_repo_dl/SAMRefiner
echo "METHOD=$METHOD SOD=$SOD THR=$THR shard $SLURM_ARRAY_TASK_ID/$NSH DSETS=$DSETS $LIM"
if [ "$METHOD" = cascadepsp ]; then
  RPY=$PY
else
  RPY=~/venvs/samrefiner/bin/python
  if [ "$METHOD" = samrefiner21 ]; then
    $RPY -c "import hydra, iopath" 2>/dev/null || { echo "samrefiner venv lacks hydra/iopath (run the setup task)"; exit 3; }
  fi
fi
$RPY scripts/run_refiners_tuned.py --method $METHOD --sod-model $SOD --thr $THR --datasets $DSETS $LIM \
    --shard $SLURM_ARRAY_TASK_ID --nshards $NSH --repo $REPO --ckpt ~/sodsam/ckpt/sam_vit_h_4b8939.pth \
    --sam2-root $SAM2_ROOT --max-hours 1.75
echo REFT_TASK_DONE
