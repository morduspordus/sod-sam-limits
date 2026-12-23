# sourced by the dec23_heldout jobs (Dec 23, review i, major 2): the paper's probes and rungs on two benchmarks that no
# design choice saw (HRSOD-TE-1k, UHRSD-TE-1k), plus the check set DUTS-TE-Chk40 that must reproduce the stored
# DUTS-TE outputs. Code ~/sodsam/code_dec23 (a copy of code_dec18 without results; the trained heads, adapters, and
# tuned votes are linked in from code_dec9/code_dec18, read only). New output folders only: output/<model>/<new set>,
# output/*_ho/.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec23
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
echo "host $(hostname) python $PY"
DS="HRSOD-TE-1k UHRSD-TE-1k DUTS-TE-Chk40"
RUN="$PY scripts/dec23_heldout_run.py"
UP=~/sodsam/up/dec23_heldout
mkdir -p $UP
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
[ -s scripts/dec23_heldout_prepare.py ] && [ -s scripts/dec23_heldout_run.py ] || { echo "missing dec23 scripts"; exit 4; }
n_ids() { $PY -c "import sys; sys.path[:0] = ['.', 'scripts']; import dec23_heldout_prepare as p; p.register(); from sodsam import data; print(len(data.list_ids('$1')))"; }
