#!/bin/bash
#SBATCH -J thur_holm05
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec25_holm_f05_%j.log
# Dec 25 (reviews dec25): the held-out Holm family at the fixed threshold 128/255 (F05) instead of F^max, so no soft
# map picks its threshold on the test images; plus each rung against the Samba map. First reruns the F^max version
# as a check that the code change leaves it unchanged. CPU.
set -e
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
cp results/dec24_heldout_holm/heldout_holm.json /tmp/holm_ref_$SLURM_JOB_ID.json
$RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers 30
$PY -I - <<PY
import json
a = json.load(open("/tmp/holm_ref_$SLURM_JOB_ID.json")); b = json.load(open("results/dec24_heldout_holm/heldout_holm.json"))
for ds in a["datasets"]:
    for k, v in a["datasets"][ds].items():
        if isinstance(v, dict) and "mean" in v:
            assert abs(v["mean"] - b["datasets"][ds][k]["mean"]) < 1e-12 and v.get("p_holm") == b["datasets"][ds][k].get("p_holm"), (ds, k)
print("FMAX_UNCHANGED")
PY
$RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers 30 --measure f05
cp results/dec24_heldout_holm/heldout_holm_f05.json $UP/
echo "HOLM_F05_DONE $(TZ=UTC date +%H:%M) UTC"
