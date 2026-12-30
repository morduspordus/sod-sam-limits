#!/bin/bash
#SBATCH -J d30_thurv
#SBATCH -c 4 --mem=24G -t 4:30:00
#SBATCH -o /u801/oveksler/sodsam/dec30_thurv_%A_%a.log
# Dec 30 evening, follow-up to jobs/dec30/thurcv.sbatch, decided after its analysis (scripts/dec30_thurcv_eval.py):
# there every THUR-trained epoch was below the untrained SAM on MSOD + MSRA-B1K, so selection kept the untrained SAM in
# all 12 runs and the test could not show what training on THUR15K finds on THUR15K. Here the epoch is selected on 600
# held-out images of the training half (THUR15K-<F>v), the network trains on the rest (THUR15K-<F>t, 2517 / 2516), and
# it is tested, as before, on the other half, the five benchmarks, HRSOD-TE, UHRSD-TE and MSOD + MSRA-B1K (whose maps
# give the validation thresholds, unchanged). Recipes, seeds and tasks as thurcv.sbatch.
# SMOKE=1: lora on 48 images, 1 epoch, test ECSSD + the other half.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
case "$(hostname)" in watgpu1008*|watgpu1109*) PY=~/venvs/sam2_bw/bin/python ;; esac
RUN="$PY scripts/dec30_thur_cv.py"
echo "python $PY"
$PY -I -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 4
$RUN check --link samba
T=${SLURM_ARRAY_TASK_ID:-0}
FOLDS=(A B); F=${FOLDS[$((T % 2))]}; O=${FOLDS[$(((T + 1) % 2))]}
if [ $(((T / 2) % 2)) = 0 ]; then M=dec; ARGS=""; else M=lora; ARGS="--lora-rank 8 --lora-lr 1e-4"; fi
S=$((T / 4))
TAG=samba_thur${F}v_${M}_s$S
TESTS="THUR15K-$O $BENCH HRSOD-TE-1k UHRSD-TE-1k $VAL"
EP=8; LIM=""
if [ "${SMOKE:-0}" = 1 ]; then TAG=samba_thur${F}v_lora_smoke; M=lora; ARGS="--lora-rank 8 --lora-lr 1e-4"; EP=1; LIM="--limit 48"
  TESTS="ECSSD THUR15K-$O"; fi
echo "task $T fold $F (train ${F}t, select ${F}v, test $O) method $M seed $S tag $TAG tests $TESTS"
$RUN scripts/finetune_sam_decoder.py --sod-model samba --train-dataset THUR15K-${F}t --val-datasets THUR15K-${F}v \
    --epochs $EP --lr 3e-5 $ARGS $LIM --seed $S --tag $TAG --max-hours 3.3 --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/dec30
cp results/samft/$TAG.json ~/sodsam/up/dec30/
echo "THURV_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
