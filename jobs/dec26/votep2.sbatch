#!/bin/bash
#SBATCH -J d26_votep2
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=48G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec26_votep2_%j.log
# Dec 26 (reviews dec26 items 1, 4): the maps of the vote retuned on the box prompt's masks (Dec 18 params, md5 equal
# to the local results/dec18_boxprompt copies), as gc_p2: Samba on the benchmarks and the held-out sets, SelfReformer
# on the benchmarks. 8 CPUs (leave the node's GPUs their CPUs).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
J=~/sodsam/code_dec18/results/tune2
$RUN scripts/save_maps.py --sod-model samba --prompt $P2 --name gc_p2 \
    --method "v2:$J/samba_MSOD+MSRA-B1K+MSRA-B4K_${P2}_linear_paper_binary_all.json" --datasets $BENCH $HELD --workers 8
$RUN scripts/save_maps.py --sod-model selfreformer --prompt $P2 --name gc_p2 \
    --method "v2:$J/selfreformer_MSOD+MSRA-B1K+MSRA-B4K_${P2}_linear_paper_binary_all.json" --datasets $BENCH --workers 8
for d in $BENCH $HELD; do echo "samba $d $(ls $SODSAM_OUT/samba/$d/gc_p2 | wc -l) of $(n_ids $d)"; done
for d in $BENCH; do echo "selfreformer $d $(ls $SODSAM_OUT/selfreformer/$d/gc_p2 | wc -l) of $(n_ids $d)"; done
echo "VOTEP2_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
