#!/bin/bash
#SBATCH -J sod_refsc
#SBATCH -p ALL --qos=normal
#SBATCH -c 16 --mem=48G -t 1:55:00
#SBATCH -o /u801/oveksler/sodsam/dec10_refsc_%j.log
# Dec 10 reviews (TVC W4), CPU only: score the refiner maps of run_refiners_tuned.py exactly as the SAMRefiner row of
# Table 3 (rescore_maps.py: Fmax of the map resized to the GT) and bootstrap them against the SOD map and the paper's
# vote. Also re-scores the original 127/255 maps (cascadepsp, samrefiner) to check that this path reproduces
# Table 3. SelfReformer's vote maps (gc_p0) are saved here from the paper's vote parameters if missing.
# Set before sbatch: SOD=samba|selfreformer T=<tuned threshold> [EXTRA="samrefiner21"] (methods with maps).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
export CUDA_VISIBLE_DEVICES=-1
W=16
P0=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
[ -s $P0 ] || { echo "missing $P0"; exit 3; }
for d in $BENCH; do
  n=$(ls $SODSAM_OUT/$SOD/$d/gc_p0 2>/dev/null | wc -l)
  if [ "$n" != "$(ls $SODSAM_OUT/$SOD/$d/sod | wc -l)" ]; then
    $PY scripts/save_maps.py --sod-model $SOD --prompt mask_zoom --name gc_p0 --method "v2:$P0" --datasets $d --workers $W
  fi
done
METHODS="cascadepsp_t$T samrefiner_t$T"
for e in $EXTRA; do METHODS="$METHODS ${e}_t$T"; done
SPECS="${SOD}_cascadepsp_old=$SOD:cascadepsp ${SOD}_samrefiner_old=$SOD:samrefiner ${SOD}_gc_p0=$SOD:gc_p0"
MAPS="sod=$SOD:sod gc=$SOD:gc_p0 cpo=$SOD:cascadepsp srfo=$SOD:samrefiner"
CMP="cpo-sod srfo-sod"
for m in $METHODS; do
  for d in $BENCH; do
    a=$(ls $SODSAM_OUT/$SOD/$d/$m | wc -l); b=$(ls $SODSAM_OUT/$SOD/$d/sod | wc -l)
    [ "$a" = "$b" ] || { echo "incomplete $SOD/$d/$m: $a of $b"; exit 4; }
  done
  k=${m%_t$T}
  SPECS="$SPECS ${SOD}_$m=$SOD:$m"
  MAPS="$MAPS $k=$SOD:$m"
  CMP="$CMP $k-sod $k-gc"
done
echo "SPECS=$SPECS"; echo "MAPS=$MAPS"; echo "CMP=$CMP"
$PY scripts/rescore_maps.py --maps $SPECS --datasets $BENCH --workers $W
$PY scripts/bootstrap_ci.py --maps $MAPS --compare $CMP --datasets $BENCH --tag refiners_$SOD --workers $W
mkdir -p $UP/dec10/refiners
cp results/bootstrap/refiners_$SOD.json $UP/dec10/refiners/
for s in $SPECS; do cp results/eval_maps_${s%%=*}.json $UP/dec10/refiners/; done
echo REFSC_DONE
