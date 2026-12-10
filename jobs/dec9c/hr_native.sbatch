#!/bin/bash
#SBATCH -J sod_hrnat
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=48G -t 2:30:00
#SBATCH --array=0-3
#SBATCH -o /u801/oveksler/sodsam/dec9c_hrnat_%A_%a.log
# Experiment 2: SAM at native resolution and HQ-SAM 2 on the high-resolution test sets (BiRefNet maps).
#   0/1: SAM 2.1 on 1024-px crops along the BiRefNet boundary, HRSOD-TE / UHRSD-TE (DIS-TE1-4 exist from Nov)
#   2:   HQ-SAM 2 with the paper's zoom-in prompt on the 1024-px copies (BiRefNet: DIS-TE1-4, HRSOD-TE, UHRSD-TE;
#        IS-Net: DIS-TE1-4), then HQ-SAM 2 on the native crops of DIS-TE1-2
#   3:   HQ-SAM 2 on the native crops of DIS-TE3-4
# Stitching: avg, gauss and one seam setting (lambda 8, sigma 10); only stitch_gauss enters the comparison.
set -e
T=$SLURM_ARRAY_TASK_ID
export SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output
cd ~/sodsam/code_dec9
nvidia-smi -L
ST="--lams 8 --sigmas 10"
if [ $T -le 1 ]; then
  case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
  export SAM2_ROOT=~/sodsam/sam2_repo
  DS=$([ $T = 0 ] && echo HRSOD-TE || echo UHRSD-TE)
  $PY scripts/run_sam_stitch.py --sod-model birefnet --datasets $DS $ST
else
  HQ=~/sodsam/samhq_repo/sam-hq2
  case "$(hostname)" in
    # Blackwell: the samhq2 venv has no sm_120 kernels; run HQ-SAM 2's source tree (its package is also named
    # sam2, pure Python without the optional CUDA extension) on the sam2_bw venv by putting it first on the path
    watgpu1008*) PY=~/venvs/sam2_bw/bin/python; export PYTHONPATH=$HQ ;;
    *) ENV=~/venvs/samhq2; PY=$ENV/bin/python
       $PY -c "import maxflow" 2>/dev/null || VIRTUAL_ENV=$ENV ~/.local/bin/uv pip install -q PyMaxflow ;;
  esac
  $PY -c "import sam2, sys; print('sam2 from', sam2.__file__); sys.exit(0 if 'samhq_repo' in sam2.__file__ else 7)"
  export SAM2_ROOT=$HQ SAM2_CKPT=$HQ/checkpoints/sam2.1_hq_hiera_large.pt
  export SAM2_CFG=configs/sam2.1/sam2.1_hq_hiera_l.yaml
  if [ $T = 2 ]; then
    $PY scripts/run_sam.py --sod-model birefnet --prompt mask_zoom --suffix _hq \
        --datasets DIS-TE1-1k DIS-TE2-1k DIS-TE3-1k DIS-TE4-1k HRSOD-TE-1k UHRSD-TE-1k
    $PY scripts/run_sam.py --sod-model isnet --prompt mask_zoom --suffix _hq --datasets DIS-TE1-1k DIS-TE2-1k DIS-TE3-1k DIS-TE4-1k
    $PY scripts/run_sam_stitch.py --sod-model birefnet --datasets DIS-TE1 DIS-TE2 $ST --suffix _hq
  else
    $PY scripts/run_sam_stitch.py --sod-model birefnet --datasets DIS-TE3 DIS-TE4 $ST --suffix _hq
  fi
fi
echo HRNAT_DONE
