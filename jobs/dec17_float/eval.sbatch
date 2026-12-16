#!/bin/bash
#SBATCH -J sod_f17eval
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec17_floateval_%j.log
# Dec 17: the 8-bit and float Samba maps, the paper's vote and the float-retuned vote on the five benchmarks and SOC-Val,
# with paired bootstraps (scripts/dec17_float_eval.py). Checks: the paper's map and vote F^max (Table 1, Table
# suppl_soc) and the paper's gc-sod intervals and n (results/bootstrap/samba.json, soc_samba.json). CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
T=results/tune2
P=$T/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
F=$T/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_float1e-06.json
B=results/bootstrap/samba.json
S=results/bootstrap/soc_samba.json
for j in $P $F $B $S; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
$PY -I scripts/dec17_float_eval.py --paper $P --float $F \
    --expect DUTS-TE 0.9312541878930554 0.9385333426733536 \
    --expect ECSSD 0.9650848863623969 0.9666962789054934 \
    --expect DUT-OMRON 0.8623071236152392 0.8663143568790934 \
    --expect PASCAL-S 0.894021591319582 0.8961257358021522 \
    --expect HKU-IS 0.9519835767448848 0.9540490873745934 \
    --expect SOC-Val 0.798110555487364 0.8030750382011992 \
    --check-boot DUTS-TE=$B ECSSD=$B DUT-OMRON=$B PASCAL-S=$B HKU-IS=$B SOC-Val=$S \
    --workers 32 --tag float_eval
mkdir -p ~/sodsam/up/dec17_float && cp results/dec17_float/float_eval.json ~/sodsam/up/dec17_float/
echo "FLOATEVAL_DONE $(TZ=UTC date +%H:%M) UTC"
