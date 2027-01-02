#!/bin/bash
#SBATCH -J d30_dsub
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000|Blackwell --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1209
#SBATCH -c 4 --mem=24G -t 2:45:00
#SBATCH -o /u801/oveksler/sodsam/dec30_dsub_%A_%a.log
# Dec 30 night (CVIU review dec30b r01, M2): the symmetric control to jobs/dec30/thurcv_v.sbatch. The same recipes
# (decoder; decoder + LoRA rank 8; 8 epochs, lr 3e-5), adapted on 2517 DUTS-TR images (out-of-fold Samba maps) with the
# epoch selected on 600 held-out DUTS-TR images (scripts/dec30_duts_sub.py: DUTS-TR-St / DUTS-TR-Sv), tested on all of
# THUR15K, the five benchmarks, HRSOD-TE, UHRSD-TE and MSOD + MSRA-B1K (whose maps give the validation thresholds).
# Tasks 0-5: method = dec (even) / lora (odd), seed = task / 2. SMOKE=1: lora on 48 images, 1 epoch, test ECSSD.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
case "$(hostname)" in watgpu1008*|watgpu1109*) PY=~/venvs/sam2_bw/bin/python ;; esac
RUN="$PY scripts/dec30_duts_sub.py"
echo "python $PY"
$PY -I -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 4
$RUN check --link
T=${SLURM_ARRAY_TASK_ID:-0}
if [ $((T % 2)) = 0 ]; then M=dec; ARGS=""; else M=lora; ARGS="--lora-rank 8 --lora-lr 1e-4"; fi
S=$((T / 2))
TAG=samba_dsub_${M}_s$S
TESTS="THUR15K $BENCH HRSOD-TE-1k UHRSD-TE-1k $VAL"
EP=8; LIM=""
if [ "${SMOKE:-0}" = 1 ]; then TAG=samba_dsub_lora_smoke; M=lora; ARGS="--lora-rank 8 --lora-lr 1e-4"; EP=1; LIM="--limit 48"
  TESTS="ECSSD"; fi
[ -e results/samft/$TAG.pt ] && [ "${SMOKE:-0}" != 1 ] && { echo "exists results/samft/$TAG.pt"; exit 4; }
echo "task $T method $M seed $S tag $TAG tests $TESTS"
$RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR-St --val-datasets DUTS-TR-Sv \
    --epochs $EP --lr 3e-5 $ARGS $LIM --seed $S --tag $TAG --max-hours 2.0 --test-datasets $TESTS
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/dec30
cp results/samft/$TAG.json ~/sodsam/up/dec30/
echo "DSUB_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
