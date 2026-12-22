#!/bin/bash
#SBATCH -J sod_hembe
#SBATCH --nice=100
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 2:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_hembe_%A_%a.log
# Dec 22: test stage of head_emb_perm.sbatch (job 1835465), whose tasks trained all 30 epochs and saved the best
# checkpoint but failed in the test stage (live_embed could not import scripts/sam_embed.py under python -I; fixed in
# train_head.py). The saved checkpoint is applied with --eval-only and the same arguments: selection sets and
# benchmarks written and scored, then the paired bootstrap. Requires the training log of task <T> to reach epoch 29.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
grep -q "resolve().parent))" scripts/train_head.py && grep -q "embed-perm" scripts/train_head.py || { echo "old code"; exit 4; }
T=$SLURM_ARRAY_TASK_ID; TAG=samba_hz_oof_emb_perm_s$T
grep -q "^epoch 29 " ~/sodsam/dec21_hembp_1835465_$T.log || { echo "training of task $T did not finish, not evaluated"; exit 4; }
[ -s results/head/$TAG.pt ] || { echo "missing checkpoint $TAG.pt"; exit 4; }
echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG, checkpoint $(ls -l --time-style=+%H:%M results/head/$TAG.pt | awk '{print $6}')"
$PY -I scripts/train_head.py --sod-model samba_oof --prompt null_perm --workers 5 --train-dataset DUTS-TR \
    --seed $T --sam-embed --embed-live --embed-perm --tag $TAG --test-datasets $BENCH --eval-only results/head/$TAG.pt
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod o=samba_hz_oof_emb_s$T:sod --compare x-sod o-x \
    --datasets $BENCH --tag $TAG --workers 5
mkdir -p $UP/heads && cp results/head/$TAG.json $UP/heads/ && cp results/bootstrap/$TAG.json $UP/heads/${TAG}_boot.json
echo "HEMBE_DONE $(TZ=UTC date +%H:%M) UTC"
