#!/bin/bash
#SBATCH -J thur_ev2
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=96G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_thur_eval_%j.log
# Dec 25: the held-out evaluation of Dec 23 (scripts/dec23_heldout_eval.py: gains over the SOD map with paired and
# nested intervals, Samba and SelfReformer, both prompts) on THUR15K. The check set and the adapters' check passed on Dec 23
# and the code is unchanged, so they are skipped. CPU.
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec23_heldout_eval.py --sets THUR15K --no-check --out-name heldout_thur.json --workers 30
cp results/dec23_heldout/heldout_thur.json $UP/
echo "THUR_EVAL2_DONE $(TZ=UTC date +%H:%M) UTC"
