# sourced by the dec18_box jobs (code copy ~/sodsam/code_dec18: sodsam/sam_prompting.py and scripts/run_sam.py carry
# the box in the zoom-in prompt; code_dec9 stays as it is, running jobs import it)
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
cd ~/sodsam/code_dec18
# watgpu1008 (Blackwell): the sam2 venv has no kernels for sm_120; sam2_bw (torch 2.8, cu128) runs on both
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
echo "host $(hostname) python $PY"
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
TUNE="MSOD MSRA-B1K MSRA-B4K"
D9=~/sodsam/code_dec9/results
UP=~/sodsam/up/dec18_box
mkdir -p $UP
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
grep -q "mask_zoom_logit_box" scripts/run_sam.py && grep -q "box=box" sodsam/sam_prompting.py || { echo "old code (NFS lag?)"; exit 4; }
