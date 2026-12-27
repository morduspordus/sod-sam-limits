#!/bin/bash
#SBATCH -J d27_strunk
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu1109
#SBATCH -c 6 --mem=40G -t 10:00:00
#SBATCH -o /u801/oveksler/sodsam/dec27_strunk_%A_%a.log
# Dec 27 (reviews dec27 r3 M5, r5 M5: the DINOv2 network is not like-for-like, since its neck, prompt branch and decoder
# start at random while SAM's adapted networks keep SAM's). SAM 2.1's pretrained Hiera-L trunk with LoRA and everything
# else built at random exactly as for DINOv2 (finetune_sam_decoder.py --init sam_trunk), with the recipe of
# jobs/dec26/dinolora.sbatch unchanged: rank 8, LoRA lr 1e-4, the random parts (neck, prompt branch, no_mem_embed,
# decoder) at 3e-4, 8 epochs, out-of-fold DUTS-TR Samba maps, selection on MSOD + MSRA-B1K, applied to the released
# Samba's maps. Task 9: smoke (200 images, 1 epoch, reload must give the same F^max). Tasks 0-2: seeds.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
# Dec 27 (user: use watgpu1008): its Blackwell GPUs need the cu128 venv, as in jobs/dec21_p2/common.sh
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python; RUN="$PY scripts/dec24_thur_run.py" ;; esac
echo "python $PY"
T=$SLURM_ARRAY_TASK_ID
ST="--init sam_trunk --no-dyn-fallback --lora-rank 8 --lora-lr 1e-4"
if [ $T = 9 ]; then
  $PY -I scripts/finetune_sam_decoder.py $ST --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-4 --limit 200 \
      --tag strunk_smoke --test-datasets ECSSD
  cp results/samft/strunk_smoke.pt results/samft/strunk_smoke_reload.pt
  $PY -I scripts/finetune_sam_decoder.py $ST --sod-model samba_oof --train-dataset DUTS-TR --tag strunk_smoke_reload \
      --eval-only --test-datasets ECSSD
  $PY -I -c "import json; a=json.load(open('results/samft/strunk_smoke.json')); b=json.load(open('results/samft/strunk_smoke_reload.json')); fa, fb = a['test']['ECSSD']['Fmax'], b['test']['ECSSD']['Fmax']; print(fa, fb, a['log'][-1].get('seconds')); assert abs(fa-fb) < 1e-6; print('RELOAD_OK')"
  cp results/samft/strunk_smoke.json $UP/
  echo "STRUNK_SMOKE_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"; exit 0
fi
$PY -I -c "import json; a=json.load(open('results/samft/strunk_smoke.json'))['test']['ECSSD']['Fmax']; b=json.load(open('results/samft/strunk_smoke_reload.json'))['test']['ECSSD']['Fmax']; assert abs(a-b) < 1e-6, (a, b); print('smoke reload ok', a, b)"
S=$T; TAG=samba_oof_strunk_s$S
$RUN scripts/finetune_sam_decoder.py $ST --sod-model samba_oof --train-dataset DUTS-TR --epochs 8 --lr 3e-4 --seed $S \
    --tag $TAG --max-hours 7.5 --test-datasets $BENCH SOC-Val $HELD $VAL
[ -s results/samft/$TAG.pt ] || { echo "missing results/samft/$TAG.pt"; exit 4; }
cp results/samft/$TAG.json $UP/
echo "STRUNK_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
