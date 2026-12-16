#!/bin/bash
#SBATCH -J sod_f17sat
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 16 --mem=32G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec17_sat_%j.log
# Dec 17: saturation of the stored 8-bit maps at the vote's clip levels and the map F^max per SOD model and benchmark
# (scripts/dec17_sat_stats.py): the seven SOD models of the paper (Table 1, Table suppl_partc), samba_halfA (fold A,
# epoch 50) and the regenerated fold-A checkpoints of Table suppl_epochs (ckpt_pred.sbatch). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
C=$SODSAM_OUT/samba_float/ckpt
M="samba=run:samba selfreformer=run:selfreformer mdsam=run:mdsam vscode=run:vscode vstpp=run:vstpp u2net=run:u2net"
M="$M u2netp=run:u2netp samba_halfA=run:samba_halfA"
for t in A_early_ep2 A_early_ep5 A_early_ep8 A_ep30 A_ep40; do
  [ -d $C/$t/png ] || { echo "missing $C/$t/png"; exit 3; }
  M="$M samba_$t=png:$C/$t/png"
done
$PY -I scripts/dec17_sat_stats.py --models $M --workers 16 --out results/dec17_float/sat_stats.json
mkdir -p ~/sodsam/up/dec17_float && cp results/dec17_float/sat_stats.json ~/sodsam/up/dec17_float/
echo "SAT_DONE $(TZ=UTC date +%H:%M) UTC"
