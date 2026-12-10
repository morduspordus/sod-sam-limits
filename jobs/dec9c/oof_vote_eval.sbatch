#!/bin/bash
#SBATCH -J sod_oofve
#SBATCH -p VISION -A vision_group -q vision --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=48G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_oofve_%j.log
# Experiment 1b, evaluation: the votes tuned on out-of-fold DUTS-TR (oof_vote_tune.sbatch) applied to the released
# Samba maps of the benchmarks and SOC-Val, next to the paper's vote; maps saved for paired bootstraps against the
# Samba map and against the paper's vote. CPU only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
P0=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
PD=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_paper_binary_all.json
ND=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_none_binary_all.json
for j in $P0 $PD $ND; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
$PY scripts/fuse_eval.py --sod-model samba --prompt mask_zoom --methods sod "v2:$P0" "v2:$PD" "v2:$ND" \
    --datasets $BENCH SOC-Val --tag samba_oof_vote --workers 8
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_zoom --method "v2:$P0" --datasets $BENCH --workers 8
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr --method "v2:$PD" --datasets $BENCH SOC-Val --workers 8
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr_unary --method "v2:$ND" --datasets $BENCH SOC-Val --workers 8
$PY scripts/bootstrap_ci.py --maps sod=samba:sod gc=samba:gc_zoom dtr=samba:gc_dtr dtru=samba:gc_dtr_unary \
    --compare dtr-sod dtr-gc dtru-sod dtr-dtru --datasets $BENCH SOC-Val --tag oof_vote --workers 8
$PY scripts/fuse_eval.py --sod-model samba_oof --prompt mask_zoom --methods sod "v2:$PD" "v2:$ND" --datasets DUTS-TR \
    --tag samba_oof_dtr --workers 8
mkdir -p $UP/oof && cp results/eval_samba_oof_vote.json results/eval_samba_oof_dtr.json results/bootstrap/oof_vote.json $UP/oof/
echo OOFVE_DONE
