#!/bin/bash
#SBATCH -J d29_enc
#SBATCH -c 4 --mem=40G -t 10:00:00
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -o /u801/oveksler/sodsam/dec29_enc_%A_%a.log
# Dec 29 (user: close "whether the adapted SAM needs SAM's encoder rather than DINOv2's"): five more seeds (3-7) of the
# two encoder networks, with the recipes of jobs/dec26/dinolora.sbatch and jobs/dec27/samtrunk.sbatch unchanged (rank 8,
# LoRA lr 1e-4, everything but the trunk new at 3e-4, 8 epochs, out-of-fold DUTS-TR Samba maps, selection on MSOD +
# MSRA-B1K, maps of the benchmarks, held-out and validation sets). Tasks 0-9 alternate the groups: even = DINOv2
# (dlora), odd = SAM's trunk (strunk), seed 3 + task / 2. Partition, account, GPU and throttle are given at sbatch
# (VISION/ALL twins, jobs/dec25_twin.sh; at most 3 running in all). Analysis: scripts/dec29_encoder.py.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
export TWIN_TAG=dec29
twin_lock
case "$(hostname)" in watgpu1008*|watgpu1109*) PY=~/venvs/sam2_bw/bin/python; RUN="$PY scripts/dec24_thur_run.py" ;; esac
echo "python $PY"
$PY -I -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 4
T=$SLURM_ARRAY_TASK_ID
S=$((3 + T / 2))
if [ $((T % 2)) = 0 ]; then G=dlora; INIT=dinov2_lora; else G=strunk; INIT=sam_trunk; fi
TAG=samba_oof_${G}_s$S
# the smoke reload checks of the earlier jobs still hold
$PY -I -c "import json; a=json.load(open('results/samft/${G}_smoke.json'))['test']['ECSSD']['Fmax']; b=json.load(open('results/samft/${G}_smoke_reload.json'))['test']['ECSSD']['Fmax']; assert abs(a-b) < 1e-6, (a, b); print('smoke reload ok', a, b)"
echo "task $T group $G init $INIT seed $S tag $TAG"
$RUN scripts/finetune_sam_decoder.py --init $INIT --no-dyn-fallback --lora-rank 8 --lora-lr 1e-4 --sod-model samba_oof \
    --train-dataset DUTS-TR --epochs 8 --lr 3e-4 --seed $S --tag $TAG --max-hours 7.5 --test-datasets $BENCH SOC-Val $HELD $VAL
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
mkdir -p ~/sodsam/up/dec29
cp results/samft/$TAG.json ~/sodsam/up/dec29/
echo "ENC_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
