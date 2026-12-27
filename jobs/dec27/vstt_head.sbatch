#!/bin/bash
#SBATCH -J d27_vsthead
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000|Blackwell
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -c 6 --mem=40G -t 16:00:00
#SBATCH --array=0-2
#SBATCH -o /u801/oveksler/sodsam/dec27_vsthead_%A_%a.log
# Dec 27 (reviews dec27 r3 M2): the DUTS-TR out-of-fold head (as the colour-region control, jobs/dec24_colreg: prompt
# slot of SAM's masks, 30 epochs, selection on MSOD + MSRA-B1K, all of DUTS-TR) with SAM's three masks and
# probabilities replaced by VST++-T's map (scripts/vstt_standin.py, prompt vstt: out-of-fold on DUTS-TR, the full
# model's elsewhere). Three seeds; test sets the benchmarks, SOC-Val and the held-out sets (validation maps written too).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
# watgpu1008 (Blackwell) needs the cu128 venv, as in jobs/dec21_p2/common.sh
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python; RUN="$PY scripts/dec24_thur_run.py" ;; esac
echo "python $PY"
S=$SLURM_ARRAY_TASK_ID
TAG=samba_hz_oof_vstt_s$S
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $SODSAM_OUT/$TAG (not overwritten)"; exit 3; }
$RUN scripts/train_head.py --sod-model samba_oof --train-dataset DUTS-TR --prompt vstt --epochs 30 --workers 5 \
    --val-datasets MSOD MSRA-B1K --seed $S --tag $TAG --test-datasets $BENCH SOC-Val $HELD
cp results/head/$TAG.json $UP/
echo "VSTT_HEAD_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
