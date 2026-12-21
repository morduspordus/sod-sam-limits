# sourced by the dec20_p2 jobs (Dec 20 CVIU reviews: the fusion head with the box + logit prompt P2).
# Code: ~/sodsam/code_dec18 (run_sam.py, sam_prompting.py, train_head.py identical to the local repo, md5 checked Dec 20).
# Output root ~/sodsam/out_p2: per SOD model, the benchmarks and MSOD / MSRA-B1K are symlinks to ~/sodsam/output (read
# only), and MSRA-B4K is a real folder whose sod/ is a symlink and whose sam_mask_zoom_logit_box/ is the new SAM run with
# probabilities (the stored Dec 18 masks have none). Nothing under ~/sodsam/output is written.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/out_p2 SELFREFORMER_ROOT=~/sodsam/selfreformer
cd ~/sodsam/code_dec18
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
echo "host $(hostname) python $PY"
P2=mask_zoom_logit_box
UP=~/sodsam/up/dec20_p2
mkdir -p $UP
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
grep -q "mask_zoom_logit_box" scripts/run_sam.py && grep -q "box=box" sodsam/sam_prompting.py || { echo "old code (NFS lag?)"; exit 4; }
make_tree() {   # $1 = SOD model
  local S=$1 d
  mkdir -p $SODSAM_OUT/$S/MSRA-B4K
  for d in MSOD MSRA-B1K DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS; do
    [ -e $SODSAM_OUT/$S/$d ] || ln -s ~/sodsam/output/$S/$d $SODSAM_OUT/$S/$d
  done
  [ -e $SODSAM_OUT/$S/MSRA-B4K/sod ] || ln -s ~/sodsam/output/$S/MSRA-B4K/sod $SODSAM_OUT/$S/MSRA-B4K/sod
  [ -e $SODSAM_OUT/$S/MSRA-B4K/sam_${P2}_stored ] || \
    ln -s ~/sodsam/output/$S/MSRA-B4K/sam_$P2 $SODSAM_OUT/$S/MSRA-B4K/sam_${P2}_stored
}
