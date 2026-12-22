#!/bin/bash
#SBATCH -J sod_embc
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=Blackwell
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 8:00:00
#SBATCH -o /u801/oveksler/sodsam/dec21_embc_bw_%j.log
# Dec 21c: twin of emb_cache.sbatch on watgpu1008 (Blackwell, sam2_bw venv), user request: try it and cancel it if
# it is slow. At start it cancels the pending watgpu208 copy (TWIN=<its job id>); if that copy already runs, it exits.
# Otherwise identical (sam_embed.py, same datasets, same checks). Nothing is deleted.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
PY=~/venvs/sam2_bw/bin/python
TWIN=${TWIN:?set TWIN to the watgpu208 copy}
st=$(squeue -h -j $TWIN -o %T 2>/dev/null)
[ "$st" = "RUNNING" ] && { echo "twin $TWIN already running, exiting"; exit 1; }
[ -n "$st" ] && scancel $TWIN && echo "cancelled pending twin $TWIN"
echo "host $(hostname) python $PY"
avail=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$avail" -ge 70 ] || { echo "only ${avail} GB free, need 70"; exit 5; }
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
[ -e $SODSAM_OUT/sam_embed/DUTS-TR ] && { echo "exists sam_embed/DUTS-TR"; exit 4; }
$PY -I scripts/sam_embed.py --datasets DUTS-TR --flip
$PY -I scripts/sam_embed.py --datasets MSOD MSRA-B1K
for d in DUTS-TR MSOD MSRA-B1K; do
  t=$($PY -I -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$d')))")
  n=$(ls $SODSAM_OUT/sam_embed/$d | grep -v "_f.npy$" | grep -c ".npy$" || true)
  echo "$d embeddings $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
n=$(ls $SODSAM_OUT/sam_embed/DUTS-TR | grep -c "_f.npy$" || true); echo "DUTS-TR flipped $n"
du -sh $SODSAM_OUT/sam_embed/*
df -h ~ | tail -1
echo "EMBC_DONE $(TZ=UTC date +%H:%M) UTC"
