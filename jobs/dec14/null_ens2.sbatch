#!/bin/bash
#SBATCH -J sod_ens2
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 32 --mem=120G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec14_ens2_%j.log
# Dec 14 (CVIU review M3): the vote for Samba with the maps of three other SOD models in place of SAM's masks, with
# SelfReformer instead of MDSAM (MDSAM is built on SAM), tuned and evaluated exactly as the paper's vote. Then the
# vote maps of this control (null_ens2) and of the earlier one (null_ens, its tuned parameters) are saved and compared,
# paired, with the paper's vote (gc_zoom) and the Samba map. CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY scripts/make_null_prompts.py --sod-model samba --kind ens2 --datasets $TUNE $BENCH --workers 32
$PY scripts/tune2.py --sod-model samba --prompt null_ens2 --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 32
J2=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_null_ens2_linear_paper_binary_all.json
J1=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_null_ens_linear_paper_binary_all.json
[ -s $J1 ] && [ -s $J2 ] || exit 4
$PY scripts/fuse_eval.py --sod-model samba --prompt null_ens2 --methods sod "v2:$J2" --datasets $BENCH --tag samba_null_ens2 --workers 32
$PY scripts/save_maps.py --sod-model samba --prompt null_ens2 --name gc_null_ens2 --method "v2:$J2" --datasets $BENCH --workers 32
$PY scripts/save_maps.py --sod-model samba --prompt null_ens --name gc_null_ens --method "v2:$J1" --datasets $BENCH --workers 32
$PY scripts/bootstrap_ci.py --maps sod=samba:sod p=samba:gc_zoom e=samba:gc_null_ens f=samba:gc_null_ens2 \
    --compare p-e p-f e-sod f-sod p-sod --datasets $BENCH --tag null_ens_paired --workers 32
mkdir -p ~/sodsam/up/dec14
cp $J2 results/eval_samba_null_ens2.json results/bootstrap/null_ens_paired.json ~/sodsam/up/dec14/
echo ENS2_DONE
