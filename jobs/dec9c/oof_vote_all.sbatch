#!/bin/bash
#SBATCH -J sod_oofvall
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 48 --mem=200G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9c_oofvall_%j.log
# Experiment 1b on ALL (CPU only, 48 workers): the same full-energy tuning as oof_vote_local.sh (paper vote: linear
# unary + paper pairwise, binary, 300 random + 2 x 80, seed 0) on the out-of-fold Samba maps of DUTS-TR, then the
# evaluation of oof_vote_eval.sbatch (benchmarks + SOC-Val, maps, paired bootstraps). The unary-only version was
# tuned locally (results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_none_binary_all.json, uploaded). The local run
# continues as a backup in case this job is preempted.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
W=48
P0=results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
PD=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_paper_binary_all.json
ND=results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_none_binary_all.json
for j in $P0 $ND; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
n=$(ls $SODSAM_OUT/samba_oof/DUTS-TR/sod | wc -l); echo "DUTS-TR maps $n"; [ $n = 10524 ] || exit 3
[ -s $PD ] || $PY scripts/tune2.py --sod-model samba_oof --prompt mask_zoom --datasets DUTS-TR --unary linear \
    --pairwise paper --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers $W
[ -s $PD ] || { echo "missing $PD"; exit 4; }
mkdir -p $UP/oof && cp $PD $UP/oof/
echo TUNED_PAPER
$PY scripts/fuse_eval.py --sod-model samba --prompt mask_zoom --methods sod "v2:$P0" "v2:$PD" "v2:$ND" \
    --datasets $BENCH SOC-Val --tag samba_oof_vote --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_p0 --method "v2:$P0" --datasets $BENCH --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr --method "v2:$PD" --datasets $BENCH SOC-Val --workers $W
$PY scripts/save_maps.py --sod-model samba --prompt mask_zoom --name gc_dtr_unary --method "v2:$ND" --datasets $BENCH SOC-Val --workers $W
$PY scripts/bootstrap_ci.py --maps sod=samba:sod gc=samba:gc_p0 dtr=samba:gc_dtr dtru=samba:gc_dtr_unary \
    --compare dtr-sod dtr-gc dtru-sod dtr-dtru gc-sod --datasets $BENCH --tag oof_vote --workers 16
$PY scripts/bootstrap_ci.py --maps sod=samba:sod gc=samba:gc_zoom dtr=samba:gc_dtr dtru=samba:gc_dtr_unary \
    --compare dtr-sod dtr-gc dtru-sod dtr-dtru gc-sod --datasets SOC-Val --tag oof_vote_soc --workers 16
$PY scripts/fuse_eval.py --sod-model samba_oof --prompt mask_zoom --methods sod "v2:$PD" "v2:$ND" --datasets DUTS-TR \
    --tag samba_oof_dtr --workers $W
cp results/eval_samba_oof_vote.json results/eval_samba_oof_dtr.json results/bootstrap/oof_vote.json \
   results/bootstrap/oof_vote_soc.json $UP/oof/
echo OOFVALL_DONE
