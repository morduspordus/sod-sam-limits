#!/bin/bash
#SBATCH -J psweep_tune
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 8 --mem=64G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/dec25_psweep_tune_%j.log
# Dec 25: the vote tuned on one prompt of the sweep with the paper's search (all 5167 tuning images), then its benchmark
# F^max and paired gain over the Samba map. 8 CPUs (leave the node's GPUs their CPUs). Usage: sbatch --export=ALL,P=<prompt>
set -e
source ~/sodsam/code_dec18/jobs/dec24_headctl/common.sh
export CUDA_VISIBLE_DEVICES=-1
TUNE="MSOD MSRA-B1K MSRA-B4K"
for d in $TUNE $BENCH; do   # the SAM twins end in any state (afterany), so check their outputs here
  n=$(ls $SODSAM_OUT/samba/$d/sam_$P | grep -c "_1.png$"); m=$($PY -I -c "import sys; sys.path.insert(0,'.'); from sodsam import data; print(len(data.list_ids('$d')))")
  [ "$n" -ge "$m" ] || { echo "SAM outputs incomplete: $P $d $n < $m"; exit 3; }
done
$PY scripts/tune2.py --sod-model samba --prompt $P --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 8
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_${P}_linear_paper_binary_all.json
[ -s $J ] || exit 4
$PY scripts/save_maps.py --sod-model samba --prompt $P --name gc_$P --method "v2:$J" --datasets $BENCH --workers 8
$PY scripts/bootstrap_ci.py --maps sod=samba:sod v=samba:gc_$P p=samba:gc_zoom --compare v-sod v-p --datasets $BENCH \
    --tag psweep_$P --workers 8
mkdir -p ~/sodsam/up/dec25_prompt; cp $J results/bootstrap/psweep_$P.json ~/sodsam/up/dec25_prompt/
echo "PSWEEP_TUNE_DONE $P $(TZ=UTC date +%H:%M) UTC"
