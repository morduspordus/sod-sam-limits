# sourced by the dec21_vst jobs (Dec 21 CVIU review, major 4: the vote's controls of Table 4 for one more recent SOD
# model, VST++-B). Code ~/sodsam/code_dec18. New folders only: output/vstpp/<ds>/sam_null_{perm,ens2} and
# gc_null_{perm,ens2}, results/tune2/vstpp_..._{null_perm,null_ens2}_..., ..._mask_zoom_..._seed<K>_rs<K>.json,
# results/dec15_retune/vstpp_<ds>.json, results/bootstrap/vstpp_nulls.json. CPU only.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
unset SODSAM_BETA2
cd ~/sodsam/code_dec18
PY=~/venvs/sam2/bin/python
echo "host $(hostname) python $PY $(TZ=UTC date +%H:%M) UTC"
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
TUNE="MSOD MSRA-B1K MSRA-B4K"
M=vstpp
PAPER=results/tune2/vstpp_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
UP=~/sodsam/up/dec21_vst
mkdir -p $UP
grep -q '"samba") if m != sod' scripts/make_null_prompts.py && grep -q "sod-model" scripts/dec15_retune_eval.py || { echo "old code (NFS lag?)"; exit 4; }
cmp -s $PAPER ~/sodc/up/vstpp_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json || { echo "paper vote json differs"; exit 4; }
