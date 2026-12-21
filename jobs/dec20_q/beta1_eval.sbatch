#!/bin/bash
#SBATCH -J sod_b1eval
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec20_b1eval_%j.log
# Dec 20: the beta^2 = 1 vote on SAM's masks against the three beta^2 = 1 null votes and the Samba map, F_1^max on the five
# benchmarks, paired bootstrap (scripts/dec20_beta1_nulls.py). Checks against results/eval_samba_beta1.json (Table S4).
source ~/sodsam/code_dec18/jobs/dec20_q/common.sh
export CUDA_VISIBLE_DEVICES=-1 SODSAM_BETA2=1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC beta2 $SODSAM_BETA2"
D9=~/sodsam/code_dec9/results
SAMJ=$D9/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_beta1.json
N=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K
for j in $SAMJ $D9/eval_samba_beta1.json ${N}_null_ens2_linear_paper_binary_all_beta1.json \
         ${N}_null_perm_linear_paper_binary_all_beta1.json ${N}_null_tta_linear_paper_binary_all_beta1.json; do
  [ -s $j ] || { echo "missing $j"; exit 3; }
done
$PY -I scripts/dec20_beta1_nulls.py --sam $SAMJ --ref $D9/eval_samba_beta1.json --workers 32 \
    --null ens2=null_ens2:${N}_null_ens2_linear_paper_binary_all_beta1.json \
           perm=null_perm:${N}_null_perm_linear_paper_binary_all_beta1.json \
           tta=null_tta:${N}_null_tta_linear_paper_binary_all_beta1.json
cp results/dec20_beta1_nulls.json $UP/
echo "B1EVAL_DONE $(TZ=UTC date +%H:%M) UTC"
