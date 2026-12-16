#!/bin/bash
#SBATCH -J sod_a16reph
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_reph_%j.log
# Dec 16 review: the MSRA-B4K head + SAM features, seed 0 (Table S-sam-embed; its embedding cache is deleted), from
# its saved state on MSOD + ECSSD with the embeddings computed live (--embed-live), against its stored F^max. That run
# was trained and scored on a Blackwell GPU (sam2_bw venv), so a small numerical difference is allowed (2e-3).
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
gpu_check
[ ! -e $SODSAM_OUT/sam_embed/MSOD ] || echo "note: MSOD embeddings are cached (embed.sbatch ran first)"
$PY scripts/train_head.py --sod-model samba --prompt mask_zoom --sam-embed --embed-live \
    --eval-only results/head/samba_hz_emb_s0.pt --val-datasets MSOD --test-datasets ECSSD --tag repro_samba_hz_emb_s0
cp results/head/repro_samba_hz_emb_s0.json $UP2/
$PY scripts/dec16_adapt.py check-f results/head/repro_samba_hz_emb_s0.json results/head/samba_hz_emb_s0.json \
    MSOD ECSSD --tol 2e-3
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo REPH_DONE
