# sourced by the dec23_obj jobs (Dec 23, draft7 review e, major 4): Samba's maps degraded with object-like errors to
# SelfReformer's F^max (scripts/dec23_degrade_samba.py) as a new SOD model samba_obj, run through the paper's vote
# pipeline with the paper's prompt (mask_zoom). Code ~/sodsam/code_dec18. New folders only: output/sam_auto_loose/
# MSRA-B4K, output/samba_obj, results/tune2/samba_obj_..., results/dec23_degrade_samba.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
echo "host $(hostname) python $PY"
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
TUNE="MSOD MSRA-B1K MSRA-B4K"
P=mask_zoom
SOD=${SOD:-samba_obj}      # samba_col: the colour-region degradation (SRC=color)
SRC=${SRC:-sam}
UP=~/sodsam/up/dec23_obj
mkdir -p $UP results/dec23_degrade_samba
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
[ -s scripts/dec23_auto_shard.py ] && [ -s scripts/dec23_degrade_samba.py ] || { echo "missing dec23 scripts (NFS lag?)"; exit 4; }
tune_json() { echo results/tune2/$1_MSOD+MSRA-B1K+MSRA-B4K_${P}_linear_paper_binary_all.json; }
n_ids() { $PY -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$1')))"; }
