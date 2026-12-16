#!/bin/bash
#SBATCH -J sod_f17smk
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 8 --mem=24G -t 0:59:00
#SBATCH -o /u801/oveksler/sodsam/dec17_floatsmoke_%j.log
# Dec 17: smoke test of tune2.py --sod-float (first 20 ids per tuning set, a tiny search) and of dec17_float_eval.py
# (first 20 ids of ECSSD and SOC-Val; the float run takes the paper's parameters with the float logit) before the real runs.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY scripts/tune2.py --sod-model samba --prompt mask_zoom --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 4 --rounds 1 --n-refine 2 --seed 0 --workers 8 --limit 20 \
    --sod-float $SODSAM_OUT/samba_float --float-eps 1e-6
J=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_lim20_float1e-06.json
[ -s $J ] || exit 4
P=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
F=results/dec17_float/smoke_float.json
mkdir -p results/dec17_float
P=$P F=$F R=$SODSAM_OUT/samba_float $PY - <<'EOF'
import json, os
d = json.load(open(os.environ["P"]))
d["sod_float"], d["float_eps"] = os.environ["R"], 1e-6
json.dump(d, open(os.environ["F"], "w"))
EOF
$PY -I scripts/dec17_float_eval.py --paper $P --float $F --datasets ECSSD SOC-Val --limit 20 --workers 8 --tag smoke
echo "FLOATSMOKE_DONE $(TZ=UTC date +%H:%M) UTC"
