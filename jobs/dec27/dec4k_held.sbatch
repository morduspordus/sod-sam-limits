#!/bin/bash
#SBATCH -J d27_dec4kho
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000|Blackwell
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1109
#SBATCH -c 6 --mem=32G -t 6:00:00
#SBATCH -a 0-5
#SBATCH -o /u801/oveksler/sodsam/dec27_dec4kho_%A_%a.log
# Dec 27 (reviews dec27c r2 M5): SAM's decoder adapted on MSRA-B4K (the first protocol's data), both prompts, three runs
# each, on the three held-out sets, so that the training-data contrast (decoder on DUTS-TR vs on MSRA-B4K, same decoder,
# same recipe) can be tested off the benchmarks. The weights are the re-evaluated ones of jobs/dec26/evalonly task 3 and
# evalfix (results/samft/<tag>_rv.pt), copied unchanged to <tag>_rvho.pt (a new tag, so that the _rv json with the
# validation and benchmark entries is not overwritten). ECSSD first reproduces the stored _rv F^max (1e-3).
#  tasks 0-2: samba_samft{,_s1,_s2} (paper's prompt); tasks 3-5: samba_samft_p2{,_s1,_s2} (box prompt)
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
case "$(hostname)" in watgpu1008*) PY=~/venvs/sam2_bw/bin/python; RUN="$PY scripts/dec24_thur_run.py" ;; esac
echo "python $PY"
TAGS=(samba_samft samba_samft_s1 samba_samft_s2 samba_samft_p2 samba_samft_p2_s1 samba_samft_p2_s2)
T=${TAGS[$SLURM_ARRAY_TASK_ID]}
case $T in *p2*) PR="--prompt logit_box" ;; *) PR="" ;; esac
SRC=results/samft/${T}_rv; NEW=${T}_rvho
[ -s $SRC.pt ] && [ -s $SRC.json ] || { echo "missing $SRC"; exit 3; }
for d in ECSSD $HELD; do
  [ -e $SODSAM_OUT/$NEW/$d ] && { echo "exists $SODSAM_OUT/$NEW/$d (not overwritten)"; exit 3; }
done
[ -e results/samft/$NEW.json ] && { echo "exists results/samft/$NEW.json"; exit 3; }
cp $SRC.pt results/samft/$NEW.pt
cmp $SRC.pt results/samft/$NEW.pt
$RUN scripts/finetune_sam_decoder.py --sod-model samba $PR --tag $NEW --eval-only --test-datasets ECSSD $HELD
$PY -I -c "import json, sys; a=json.load(open('results/samft/$NEW.json'))['test']['ECSSD']['Fmax']; b=json.load(open('$SRC.json'))['test']['ECSSD']['Fmax']; print('repro ECSSD $NEW', a, b, a-b); sys.exit(0 if abs(a-b) < 1e-3 else 6)"
for d in $HELD; do
  n=$(ls $SODSAM_OUT/$NEW/$d/sod 2>/dev/null | wc -l); echo "maps $d $n"
done
cp results/samft/$NEW.json $UP/
echo "DEC4KHO_DONE $NEW $(TZ=UTC date '+%m-%d %H:%M') UTC"
