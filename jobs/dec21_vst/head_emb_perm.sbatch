#!/bin/bash
#SBATCH -J sod_hembp
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 5:59:00
#SBATCH --array=0-2%2
#SBATCH -o /u801/oveksler/sodsam/dec21_hembp_%A_%a.log
# Dec 21c review (major 2): the null of the head with SAM's image embedding (Table 5, ".011"). Retrained exactly as
# code_dec9 jobs/dec16_adapt/head.sbatch (samba_hz_oof_emb_s<seed>: out-of-fold DUTS-TR maps, zoom-in prompt, 30 epochs,
# selection on MSOD + MSRA-B1K, test embeddings computed live), but every SAM input comes from ANOTHER image: SAM's masks
# and probabilities of the null_perm prompt and, with --embed-perm, the embedding of that same other image (perm.json).
# Seeds 0-2. SOC-Val left out (no null_perm masks). Paired bootstrap: x-sod (null head), o-x (head with SAM's own inputs).
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
unset CUDA_VISIBLE_DEVICES
nvidia-smi -L; $PY -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" || exit 4
grep -q "embed-perm" scripts/train_head.py || { echo "old code"; exit 4; }
T=$SLURM_ARRAY_TASK_ID; TAG=samba_hz_oof_emb_perm_s$T
[ -e $SODSAM_OUT/$TAG ] && { echo "exists $TAG"; exit 4; }
[ -d $SODSAM_OUT/samba_hz_oof_emb_s$T ] || { echo "no reference head maps"; exit 4; }
echo "job ${SLURM_ARRAY_JOB_ID}_$T tag $TAG"
$PY -I scripts/train_head.py --sod-model samba_oof --prompt null_perm --epochs 30 --workers 5 --train-dataset DUTS-TR \
    --seed $T --sam-embed --embed-live --embed-perm --tag $TAG --test-datasets $BENCH
$PY -I scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod o=samba_hz_oof_emb_s$T:sod --compare x-sod o-x \
    --datasets $BENCH --tag $TAG --workers 5
mkdir -p $UP/heads && cp results/head/$TAG.json $UP/heads/ && cp results/bootstrap/$TAG.json $UP/heads/${TAG}_boot.json
echo "HEMBP_DONE $(TZ=UTC date +%H:%M) UTC"
