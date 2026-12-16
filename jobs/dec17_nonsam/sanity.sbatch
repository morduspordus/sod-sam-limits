#!/bin/bash
#SBATCH -J sod_n17san
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint="ADA6000|Blackwell" --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=40G -t 3:30:00
#SBATCH -o /u801/oveksler/sodsam/dec17n_sanity_%j.log
# Dec 17 review, before the runs (run.sbatch depends on this job):
#  (0) calibrate the 16,128 position-embedding numbers of the ImageNet trunk in SAM 2's form to reproduce the ImageNet
#      Hiera's own features at 224 (scripts/nonsam_pos_calib.py; unlabeled DUTS-TR images; checked on ECSSD)
#  (a) the SAM LoRA run on the out-of-fold DUTS-TR maps, seed 0 (Table S-adapt-oof), from its saved state through the
#      modified trainer with the new options off (state copied to a repro17_ tag): DUTS-TE and ECSSD F^max as stored
#  (b) smoke of the non-SAM control (--init imagenet_hiera): 48 images, 1 epoch, test ECSSD; then the saved state
#      reloaded with --eval-only must give the same ECSSD F^max (the state holds every non-loaded tensor)
#  (c) the same SAM LoRA seed-0 state with --no-dyn-fallback (the setting of the non-SAM control) on the benchmarks
#      + SOC-Val, with the paired bootstrap against the Samba map: the effect of the fallback on the SAM run
source ~/sodsam/code_dec9/jobs/dec17_nonsam/common.sh
gpu_check
# the stored LoRA state was trained and scored on an Ada GPU: on Blackwell (watgpu1008, sam2_bw) allow 2e-3
case "$(hostname)" in watgpu1008*) TOL=2e-3 ;; *) TOL=2e-4 ;; esac
echo "reproduction tolerance $TOL on $(nvidia-smi --query-gpu=name --format=csv,noheader)"
$PY scripts/nonsam_pos_calib.py --weights $HIERA_W --out $HIERA_POS --report results/nonsam/pos_calib.json
cp results/nonsam/pos_calib.json $UP3/
$PY -c "import json; d = json.load(open('results/nonsam/pos_calib.json')); c, l = d['calibrated_pos'], d['lstsq_pos']; assert c['stage4_cos'] >= l['stage4_cos'] - 0.01, (c, l); print('POS_CALIB_OK', c)"
cp results/samft/samba_oof_samft_lora_s0.pt results/samft/repro17_samba_oof_samft_lora_s0.pt
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 \
    --tag repro17_samba_oof_samft_lora_s0 --eval-only --test-datasets DUTS-TE ECSSD
$PY scripts/dec16_adapt.py check-f results/samft/repro17_samba_oof_samft_lora_s0.json \
    results/samft/samba_oof_samft_lora_s0.json DUTS-TE ECSSD --tol $TOL
cp results/samft/repro17_samba_oof_samft_lora_s0.json $UP3/
NS="--init imagenet_hiera --no-dyn-fallback --hiera-weights $HIERA_W --hiera-pos $HIERA_POS"
$PY scripts/finetune_sam_decoder.py $NS --sod-model samba_oof --train-dataset DUTS-TR --epochs 1 --lr 3e-5 \
    --lora-rank 8 --lora-lr 1e-4 --limit 48 --tag nonsam_lora_smoke --test-datasets ECSSD
cp results/samft/nonsam_lora_smoke.pt results/samft/nonsam_lora_smoke_reload.pt
$PY scripts/finetune_sam_decoder.py $NS --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 \
    --tag nonsam_lora_smoke_reload --eval-only --test-datasets ECSSD
$PY scripts/dec16_adapt.py check-f results/samft/nonsam_lora_smoke_reload.json results/samft/nonsam_lora_smoke.json \
    ECSSD --tol 1e-6
cp results/samft/nonsam_lora_smoke.json results/samft/nonsam_lora_smoke_reload.json $UP3/
TAG=samba_oof_samft_lora_nofb_s0
cp results/samft/samba_oof_samft_lora_s0.pt results/samft/$TAG.pt
$PY scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 --no-dyn-fallback \
    --tag $TAG --eval-only --test-datasets $BENCH SOC-Val
cp results/samft/$TAG.json $UP3/
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=$TAG:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag oof_$TAG --workers 4
cp results/bootstrap/oof_$TAG.json $UP3/${TAG}_boot.json
$PY scripts/dec17_nonsam.py check-run $UP3/$TAG.json $UP3/${TAG}_boot.json
df -h ~ | tail -1
echo "end $(TZ=UTC date '+%m-%d %H:%M') UTC"
echo SANITY_DONE
