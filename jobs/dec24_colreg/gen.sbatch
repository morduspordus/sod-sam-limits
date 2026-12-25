#!/bin/bash
#SBATCH -J colreg_gen
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_colreg_gen_%j.log
# Dec 24 (review dec24e M1): SAM-free colour-region stand-ins of SAM's three masks (scripts/dec24_colreg.py). CPU only.
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY -I scripts/dec24_colreg.py --sod-model samba_oof --workers 30 --datasets MSOD MSRA-B1K $BENCH DUTS-TR HRSOD-TE-1k UHRSD-TE-1k SOC-Val
for d in MSOD MSRA-B1K $BENCH DUTS-TR HRSOD-TE-1k UHRSD-TE-1k SOC-Val; do
  t=$($PY -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$d')))")
  n=$(ls $SODSAM_OUT/samba_oof/$d/sam_colreg | grep -c "_3_p.png$" || true)
  echo "$d colreg $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
echo "COLREG_GEN_DONE $(TZ=UTC date +%H:%M) UTC"
