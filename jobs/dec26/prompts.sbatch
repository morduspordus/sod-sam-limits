#!/bin/bash
#SBATCH -J d26_prm
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 4:00:00
#SBATCH -a 0-1
#SBATCH -o /u801/oveksler/sodsam/dec26_prm_%A_%a.log
# Dec 26 (review dec26 r3 M1): two standard SAM-side refinements of the box prompt for the vote with Samba, on the
# tuning images and the benchmarks (masks only; the vote uses no probabilities). Task 0: mask_zoom_logit_box_it2, the
# box prompt and two rounds of iterative mask feedback (SamRunner._predict_iter). Task 1: HQ-SAM 2 with the box prompt
# (sam_mask_zoom_logit_box_hq; the samhq2 venv and HQ-SAM 2's checkpoint, as jobs/dec12/hq_vd.sbatch). The vote is then
# retuned on each with the paper's search (jobs/dec25_prompt/tune.sbatch with P=<subdir without sam_>).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
twin_lock
T=$SLURM_ARRAY_TASK_ID
SETS="MSOD MSRA-B1K MSRA-B4K $BENCH"
if [ $T = 0 ]; then
  $PY -I scripts/run_sam.py --sod-model samba --prompt mask_zoom_logit_box_it2 --datasets $SETS
  for d in $SETS; do count_sam samba $d sam_mask_zoom_logit_box_it2; done
else
  HQ=~/sodsam/samhq_repo/sam-hq2
  PY=~/venvs/samhq2/bin/python
  $PY -c "import sam2, sys; print('sam2 from', sam2.__file__); sys.exit(0 if 'samhq_repo' in sam2.__file__ else 7)"
  export SAM2_ROOT=$HQ SAM2_CKPT=$HQ/checkpoints/sam2.1_hq_hiera_large.pt SAM2_CFG=configs/sam2.1/sam2.1_hq_hiera_l.yaml
  $PY scripts/run_sam.py --sod-model samba --prompt $P2 --suffix _hq --datasets $SETS     # as hq_vd.sbatch (no -I)
  PY=~/venvs/sam2/bin/python
  for d in $SETS; do count_sam samba $d sam_${P2}_hq; done
fi
df -h ~ | tail -1
echo "PRM_DONE $T $(TZ=UTC date '+%m-%d %H:%M') UTC"
