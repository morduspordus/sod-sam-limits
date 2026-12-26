#!/bin/bash
#SBATCH -J d26_p2head
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 3:00:00
#SBATCH -a 0-5
#SBATCH -o /u801/oveksler/sodsam/dec26_p2head_%A_%a.log
# Dec 26 (reviews dec26 item 1): the second protocol's frozen-SAM heads with the box prompt. Exactly the DUTS-TR heads
# (jobs/dec16_adapt/head.sbatch and its embedding variant: out-of-fold maps, 30 epochs, selection on MSOD + MSRA-B1K,
# whose maps are written too) with SAM's masks and probabilities of the box prompt (sam_mask_zoom_logit_box_pr of
# jobs/dec26/sam_pr.sbatch). Tasks 0-2: samba_hz_oof_p2_s<seed>; tasks 3-5: with SAM's image embedding,
# samba_hz_oof_emb_p2_s<seed>. Test sets: the benchmarks and the held-out sets. Run after sam_pr (afterany: the inputs
# are checked here).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
source ~/sodsam/code_dec26/jobs/dec25_twin.sh
twin_lock
count_sam samba_oof DUTS-TR sam_${P2}_pr 1
for d in $VAL $BENCH $HELD; do count_sam samba_oof $d sam_${P2}_pr 1; done
T=$SLURM_ARRAY_TASK_ID; S=$((T % 3))
if [ $T -lt 3 ]; then TAG=samba_hz_oof_p2_s$S; EMB=""; else TAG=samba_hz_oof_emb_p2_s$S; EMB="--sam-embed --embed-live"; fi
$RUN scripts/train_head.py --sod-model samba_oof --prompt ${P2}_pr --epochs 30 --workers 5 --train-dataset DUTS-TR \
    --seed $S $EMB --tag $TAG --test-datasets $BENCH $HELD
cp results/head/$TAG.json $UP/
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP/${TAG}_boot.json
echo "P2HEAD_DONE $TAG $(TZ=UTC date '+%m-%d %H:%M') UTC"
