#!/bin/bash
#SBATCH -J sod_hqvd
#SBATCH --nice=100
# Partition and GPU on the command line: VISION and ALL twins (twin.sh).
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 0:50:00
#SBATCH -o /u801/oveksler/sodsam/dec12_hqvd_%j.log
# IJCV Q7: the vote with HQ-SAM 2 masks for IS-Net. Stage 1: HQ-SAM 2 with the paper's zoom-in prompt on IS-Net's
# maps of DIS-VD-1k (the vote's tuning set), as dec9c/hr_native.sbatch task 2 did for DIS-TE1-4-1k (masks and
# scores, no probabilities). Stage 2: hq_tune.sbatch, stage 3: hq_eval.sbatch.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
source ~/sodsam/code_dec9/jobs/dec12/twin.sh
twin_lock
HQ=~/sodsam/samhq_repo/sam-hq2
case "$(hostname)" in
  # Blackwell: the samhq2 venv has no sm_120 kernels; HQ-SAM 2's source tree (package also named sam2) on sam2_bw
  watgpu1008*) PY=~/venvs/sam2_bw/bin/python; export PYTHONPATH=$HQ ;;
  *) PY=~/venvs/samhq2/bin/python ;;
esac
$PY -c "import sam2, sys; print('sam2 from', sam2.__file__); sys.exit(0 if 'samhq_repo' in sam2.__file__ else 7)"
gpu_check
export SAM2_ROOT=$HQ SAM2_CKPT=$HQ/checkpoints/sam2.1_hq_hiera_large.pt SAM2_CFG=configs/sam2.1/sam2.1_hq_hiera_l.yaml
$PY scripts/run_sam.py --sod-model isnet --prompt mask_zoom --suffix _hq --datasets DIS-VD-1k
n=$(ls $SODSAM_OUT/isnet/DIS-VD-1k/sam_mask_zoom_hq | wc -l); echo "hq files $n"; [ "$n" = 1411 ] || exit 5
echo "HQVD_DONE $(date +%H:%M)"
