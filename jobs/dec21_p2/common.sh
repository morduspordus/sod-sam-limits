# sourced by the dec21_p2 jobs (Dec 21 CVIU review, major 1: the box prompt P2 for all seven SOD models of Fig. 2 and
# Table 2). Code ~/sodsam/code_dec18. New folders only: output/<sod>/<ds>/sam_mask_zoom_logit_box for the five models that
# have none (mdsam vscode vstpp u2net u2netp), results/tune2/<sod>_..._mask_zoom_logit_box_..., results/dec21_p2/.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
echo "host $(hostname) python $PY"
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
TUNE="MSOD MSRA-B1K MSRA-B4K"
P2=mask_zoom_logit_box
NEW=(mdsam vscode vstpp u2net u2netp)
ALL7=(mdsam vscode vstpp u2net u2netp samba selfreformer)
UP=~/sodsam/up/dec21_p2
mkdir -p $UP results/dec21_p2
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
grep -q "mask_zoom_logit_box" scripts/run_sam.py && grep -q "box=box" sodsam/sam_prompting.py || { echo "old code (NFS lag?)"; exit 4; }
[ -s scripts/dec21_p2_models.py ] && [ -s scripts/dec21_p2_share_boot.py ] || { echo "missing dec21 scripts"; exit 4; }
tune_json() { echo results/tune2/$1_MSOD+MSRA-B1K+MSRA-B4K_${P2}_linear_paper_binary_all.json; }
n_ids() { $PY -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$1')))"; }
