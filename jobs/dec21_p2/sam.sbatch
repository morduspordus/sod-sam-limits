#!/bin/bash
#SBATCH -J sod_p2m_sam
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 2:59:00
#SBATCH --array=0-4%2
#SBATCH -o /u801/oveksler/sodsam/dec21_p2sam_%A_%a.log
# Dec 21: SAM 2.1 (Hiera-L) with the box prompt P2 (mask_zoom_logit_box, exactly the Dec 18 run for Samba and
# SelfReformer) for the five other SOD models of Fig. 2, on the vote's tuning sets and the five benchmarks. Masks and
# scores only (no probability maps: the vote and the oracle need none).  task 0-4 mdsam vscode vstpp u2net u2netp
source ~/sodsam/code_dec18/jobs/dec21_p2/common.sh
SOD=${NEW[$SLURM_ARRAY_TASK_ID]}
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
gpu_check
for d in $TUNE $BENCH; do
  t=$(n_ids $d); n=$(ls $SODSAM_OUT/$SOD/$d/sod | grep -c "\.png$" || true)
  echo "$SOD $d sod maps $n ids $t"
  [ "$n" = "$t" ] || { echo "count mismatch (sod maps)"; exit 5; }
done
$PY -I scripts/run_sam.py --sod-model $SOD --prompt $P2 --datasets $TUNE $BENCH
for d in $TUNE $BENCH; do
  t=$(n_ids $d); O=$SODSAM_OUT/$SOD/$d/sam_$P2
  n=$(ls $O | grep -c "_3.png$" || true)
  s=$($PY -c "import json; print(len(json.load(open('$O/scores.json'))))")
  echo "$SOD $d masks $n scores $s ids $t $(du -sh $O | cut -f1)"
  [ "$n" = "$t" ] && [ "$s" = "$t" ] || { echo "count mismatch"; exit 5; }
done
df -h ~ | tail -1
echo "P2MSAM_DONE $(TZ=UTC date +%H:%M) UTC"
