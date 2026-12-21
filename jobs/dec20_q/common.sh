# sourced by the dec20_q jobs (Dec 20 review questions: Q1 vote in a band around the SOD contour, Q2 vote tuned for the
# boundary F-measure, Q3 SAM decoder fine-tuned on the image alone). Code ~/sodsam/code_dec18 with tune2.py (--objective),
# finetune_sam_decoder.py (--image-only) and dec20_vote_variants.py of the local repo (Dec 20); the defaults of both edited
# scripts reproduce the previous versions (tune2: identical result json on a 36-image smoke run). Output ~/sodsam/output.
set -e
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
cd ~/sodsam/code_dec18
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python ;; *) PY=~/venvs/sam2/bin/python ;; esac
echo "host $(hostname) python $PY"
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
TUNE="MSOD MSRA-B1K MSRA-B4K"
UP=~/sodsam/up/dec20_q
mkdir -p $UP
gpu_check() { nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4; }
grep -q -- '"--objective"' scripts/tune2.py && grep -q -- '"--image-only"' scripts/finetune_sam_decoder.py \
  && [ -s scripts/dec20_vote_variants.py ] || { echo "old code (NFS lag?)"; exit 4; }
