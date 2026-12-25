#!/bin/bash
#SBATCH -J dec_bench
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=48G -t 1:59:00
#SBATCH -a 0-5
#SBATCH -o /u801/oveksler/sodsam/dec25_dec_bench_%A_%a.log
# Dec 25 (reviews dec25b r2, r3): the maps of the DUTS-TR adapted SAMs (decoder, decoder + LoRA, seeds 0-2) on the five
# benchmarks, so that every second-protocol rung can be scored at its validation threshold there and compared with the
# frozen-SAM heads run by run (scripts/dec25_bench_checks.py). Eval-only of the stored checkpoints, exactly as
# jobs/dec25_tune/maps.sbatch; the code_dec23 results/samft/<tag>.json that eval-only rewrites is backed up first, and the
# script checks each benchmark F^max against the training-time value of code_dec9 (1e-3, other GPU).
#   0-2  decoder, seed T          3-5  decoder + LoRA, seed T-3
T=$SLURM_ARRAY_TASK_ID
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
gpu_check
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
mkdir -p results/backup_dec25_bench_t$T; cp results/samft/*.json results/backup_dec25_bench_t$T/ 2>/dev/null || true
if [ $T -lt 3 ]; then S=$T; D=$([ $S = 0 ] && echo samba_oof_samft || echo samba_oof_samft_s$S); L=""
else S=$((T - 3)); D=samba_oof_samft_lora_s$S; L="--lora-rank 8"; fi
$RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR $L --eval-only --tag $D --test-datasets $BENCH
$PY -I - <<PY
import json
a = json.load(open("results/samft/$D.json"))["test"]
b = json.load(open("/u801/oveksler/sodsam/code_dec9/results/samft/$D.json"))["test"]
for ds in "$BENCH".split():
    print(ds, a[ds]["Fmax"], b[ds]["Fmax"])
    assert abs(a[ds]["Fmax"] - b[ds]["Fmax"]) < 1e-3, ds
print("REPRO_OK $D")
PY
echo "DEC_BENCH_DONE $(TZ=UTC date +%H:%M) UTC"
