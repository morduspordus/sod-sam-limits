#!/bin/bash
#SBATCH -J sod_vstnull
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 48 --mem=110G -t 3:59:00
#SBATCH --array=0-1
#SBATCH -o /u801/oveksler/sodsam/dec21_vstnull_%A_%a.log
# Dec 21 (CVIU review, major 4): the null votes of Table 4 for VST++-B, exactly as Samba's (jobs/dec14/null_ens2.sbatch,
# dec9 null_perm): the null "prompt" on the tuning sets and the benchmarks, the paper's search on all 5167 tuning images
# (300 + 2 x 80, seed 0), evaluation, and the vote maps saved for the paired bootstrap (boot.sbatch).
#   task 0 null_ens2 (SelfReformer, VSCode-S, Samba: no SAM), 1 null_perm (VST++-B's SAM masks of another image)
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
T=$SLURM_ARRAY_TASK_ID
KS=(ens2 perm); K=${KS[$T]}; P=null_$K
echo "job ${SLURM_ARRAY_JOB_ID}_$T prompt $P"
J=results/tune2/${M}_MSOD+MSRA-B1K+MSRA-B4K_${P}_linear_paper_binary_all.json
[ -e $J ] && { echo "exists $J"; exit 4; }
$PY -I scripts/make_null_prompts.py --sod-model $M --kind $K --datasets $TUNE $BENCH --workers 46
$PY -I scripts/tune2.py --sod-model $M --prompt $P --datasets $TUNE --unary linear --pairwise paper \
    --output binary --tune-half all --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 46
[ -s $J ] || { echo "missing $J"; exit 4; }
$PY -I scripts/fuse_eval.py --sod-model $M --prompt $P --methods sod "v2:$J" --datasets $BENCH --tag ${M}_$P --workers 46
$PY -I scripts/save_maps.py --sod-model $M --prompt $P --name gc_$P --method "v2:$J" --datasets $BENCH --workers 46
for d in $BENCH; do
  n=$(ls $SODSAM_OUT/$M/$d/gc_$P | grep -c "\.png$" || true); t=$(ls $SODSAM_OUT/$M/$d/sod | grep -c "\.png$" || true)
  echo "$d gc_$P $n sod $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
cp $J results/eval_${M}_$P.json $UP/
echo "VSTNULL_DONE $(TZ=UTC date +%H:%M) UTC"
