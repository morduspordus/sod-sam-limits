#!/bin/bash
#SBATCH -J d27_vstinf
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu1109
#SBATCH -c 4 --mem=24G -t 4:00:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec27_vstinf_%A_%a.log
# Dec 27 (reviews dec27 r3 M2): VST++-T maps (scripts/vstt_infer.py, official test transform). Task 0: the half-A model
# on the DUTS-TR images it did not see, task 1 the same for half B (both into the SOD model vstt_oof); task 2: the
# full-DUTS-TR model on the validation, benchmark, SOC-Val and held-out sets (SOD model vstt).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
VPY=~/venvs/sodc/bin/python
V=~/sodc/vstt
case $SLURM_ARRAY_TASK_ID in
  0) $VPY scripts/dec24_thur_run.py scripts/vstt_infer.py --ckpt $V/run_A/RGB_VST.pth --name vstt_oof --datasets DUTS-TR \
         --ids $V/data/A_predict.txt ;;
  1) $VPY scripts/dec24_thur_run.py scripts/vstt_infer.py --ckpt $V/run_B/RGB_VST.pth --name vstt_oof --datasets DUTS-TR \
         --ids $V/data/B_predict.txt ;;
  2) $VPY scripts/dec24_thur_run.py scripts/vstt_infer.py --ckpt $V/run_full/RGB_VST.pth --name vstt \
         --datasets $VAL $BENCH SOC-Val $HELD ;;
esac
echo "VSTT_INFER_JOB_DONE $SLURM_ARRAY_TASK_ID $(TZ=UTC date '+%m-%d %H:%M') UTC"
