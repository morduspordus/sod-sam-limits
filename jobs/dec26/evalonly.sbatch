#!/bin/bash
#SBATCH -J d26_eval
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 4:00:00
#SBATCH -a 0-3
#SBATCH -o /u801/oveksler/sodsam/dec26_eval_%A_%a.log
# Dec 26 (reviews dec26 items 1-2): maps of stored models on the validation images MSOD + MSRA-B1K (for each map's
# validation threshold) and, for the box prompt's rungs, on the held-out sets. Every run first reproduces a stored
# benchmark F^max (tolerance 1e-3: another GPU, bfloat16).
#  0  first-protocol heads with the box prompt, samba_hzp2_s0-2 (Dec 20 weights): VAL, benchmarks, held-out sets
#  1  selfreformer_hzp2_s0-2: VAL + benchmarks; our head selfreformer_hz (seed 0) with the paper's prompt: VAL
#  2  second-protocol adapted SAMs with the box prompt (decoder, decoder + LoRA; 3 seeds each; tags <tag>_rv): VAL,
#     held-out sets, ECSSD (the reproduction check)
#  3  decoders adapted on MSRA-B4K, with the box prompt (samba_samft_p2*) and the paper's (samba_samft*): VAL + ECSSD
# Run after sam_pr task 1 (afterany: inputs checked here).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
twin_lock
T=$SLURM_ARRAY_TASK_ID
mkdir -p results/samft results/head
check() {   # $1 new json, $2 stored json, $3 dataset: the two F^max agree within 1e-3
  $PY -I -c "import json, sys; a=json.load(open('$1'))['test']['$3']['Fmax']; b=json.load(open('$2'))['test']['$3']['Fmax']; print('repro $3', '$1', a, b, a-b); sys.exit(0 if abs(a-b) < 1e-3 else 6)"
}
if [ $T = 0 ]; then
  for d in $VAL $BENCH $HELD; do count_sam samba $d sam_${P2}_pr 1; done
  for S in 0 1 2; do
    TAG=samba_hzp2_s$S
    $RUN scripts/train_head.py --sod-model samba --prompt ${P2}_pr --eval-only ~/sodsam/code_dec18/results/head/$TAG.pt \
        --val-datasets $VAL --test-datasets $BENCH $HELD --tag $TAG --workers 5
    check results/head/$TAG.json ~/sodsam/code_dec18/results/head/$TAG.json DUTS-TE
    cp results/head/$TAG.json $UP/${TAG}_eval.json
  done
elif [ $T = 1 ]; then
  for S in 0 1 2; do
    TAG=selfreformer_hzp2_s$S
    $RUN scripts/train_head.py --sod-model selfreformer --prompt $P2 --eval-only ~/sodsam/code_dec18/results/head/$TAG.pt \
        --val-datasets $VAL --test-datasets $BENCH --tag $TAG --workers 5
    check results/head/$TAG.json ~/sodsam/code_dec18/results/head/$TAG.json DUTS-TE
    cp results/head/$TAG.json $UP/${TAG}_eval.json
  done
  $RUN scripts/train_head.py --sod-model selfreformer --prompt mask_zoom --eval-only ~/sodsam/code_dec9/ckpt/selfreformer_hz.pt \
      --val-datasets MSOD --test-datasets MSRA-B1K ECSSD --tag selfreformer_hz_tune --workers 5
  $PY -I -c "import json, sys; a=json.load(open('results/head/selfreformer_hz_tune.json'))['test']['ECSSD']['Fmax']; b=json.load(open('$UP/ref_selfreformer_hz.json'))['test']['ECSSD']['Fmax']; print('repro ECSSD', a, b); sys.exit(0 if abs(a-b) < 1e-3 else 6)"
  cp results/head/selfreformer_hz_tune.json $UP/
elif [ $T = 2 ]; then
  for TAG in samba_oof_samft_p2 samba_oof_samft_p2_s1 samba_oof_samft_p2_s2 \
             samba_oof_samft_lora_p2 samba_oof_samft_lora_p2_s1 samba_oof_samft_lora_p2_s2; do
    case $TAG in *lora*) L="--lora-rank 8" ;; *) L="" ;; esac
    cp ~/sodsam/code_dec18/results/samft/$TAG.pt results/samft/${TAG}_rv.pt
    $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --prompt logit_box $L --tag ${TAG}_rv --eval-only \
        --test-datasets ECSSD $VAL $HELD
    check results/samft/${TAG}_rv.json ~/sodsam/code_dec18/results/samft/$TAG.json ECSSD
    cp results/samft/${TAG}_rv.json $UP/
  done
else
  for TAG in samba_samft_p2 samba_samft_p2_s1 samba_samft_p2_s2 samba_samft samba_samft_s1 samba_samft_s2; do
    case $TAG in *p2*) PR="--prompt logit_box"; SRC=code_dec18 ;; *) PR=""; SRC=code_dec9 ;; esac
    cp ~/sodsam/$SRC/results/samft/$TAG.pt results/samft/${TAG}_rv.pt
    $RUN scripts/finetune_sam_decoder.py --sod-model samba $PR --tag ${TAG}_rv --eval-only --test-datasets ECSSD $VAL
    ref=~/sodsam/$SRC/results/samft/$TAG.json
    if [ -s $ref ]; then check results/samft/${TAG}_rv.json $ref ECSSD
    else echo "no stored json for $TAG (its ECSSD F^max is checked in the analysis)"; fi
    cp results/samft/${TAG}_rv.json $UP/
  done
fi
echo "EVAL_DONE $T $(TZ=UTC date '+%m-%d %H:%M') UTC"
