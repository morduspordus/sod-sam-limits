#!/bin/bash
#SBATCH -J d26_meas
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208,watgpu1109
#SBATCH -c 8 --mem=64G -t 8:00:00
#SBATCH -o /u801/oveksler/sodsam/dec26_meas_%j.log
# Dec 26 (reviews dec26 items 1, 2, 4): scripts/dec26_measures.py, the main table's rows for both prompts under F^max,
# F at validation thresholds, weighted F, mean / max / adaptive E, S_alpha and MAE, with paired intervals. Inputs: the
# box-prompt votes (votep2.sbatch), the box-prompt heads re-evaluated with their validation maps (evalonly.sbatch tasks
# 0-1), our head's retrained seeds (p1heads.sbatch), SelfReformer's head maps (uploaded from the local output). A smoke on
# 20 images per dataset first. Reference values in up/dec26/ref (uploaded) plus the re-evaluation jsons copied here.
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
export CUDA_VISIBLE_DEVICES=-1
PY=~/venvs/iseg/bin/python; RUN="$PY scripts/dec24_thur_run.py"     # pydensecrf is in the iseg venv (as dec16_crf)
REF=$UP/ref
mkdir -p $REF/heads
for s in samba selfreformer; do for S in 0 1 2; do cp $UP/${s}_hzp2_s${S}_eval.json $REF/heads/${s}_hzp2_s${S}.json; done; done
$RUN scripts/dec26_measures.py --ref-dir $REF --workers 8 --limit 20 --out results/dec26_measures/smoke.json
$RUN scripts/dec26_measures.py --ref-dir $REF --workers 8
cp results/dec26_measures/measures.json $UP/
echo "MEAS_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
