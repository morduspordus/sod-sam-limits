#!/bin/bash
#SBATCH -J sod_ho_gpu
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=48G -t 5:59:00
#SBATCH -o /u801/oveksler/sodsam/dec23_hogpu_%j.log
# Dec 23 (review i, major 2): GPU steps on HRSOD-TE-1k, UHRSD-TE-1k and the check set DUTS-TE-Chk40.
#  1 Samba's official test code (as soc_empty_gpu.sbatch), imported with run_sod.py; SelfReformer with run_sod.py
#  2 SAM 2.1 with the paper's prompt (mask_zoom, probabilities saved for the heads) and the box prompt
#  3 the trained heads, --eval-only, under new tags *_ho: the paper's first-run heads (ckpt/<m>_hz.pt), and the
#    DUTS-TR out-of-fold heads without and with SAM's embedding, three runs each (results/head/*.pt)
#  4 the DUTS-TR adapted SAMs, --eval-only: the decoder and the decoder with LoRA, three runs each (results/samft/*.pt)
# The vote, the oracle and all scoring run on CPU (cpu.sbatch).
source ~/sodsam/code_dec23/jobs/dec23_heldout/common.sh
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
gpu_check
$PY -I scripts/dec23_heldout_prepare.py --samba-root ~/samba/Samba
for d in $DS; do echo "$d ids $(n_ids $d)"; done
# 1 SOD maps
PRED=/u801/oveksler/samba/preds_heldout
(cd ~/samba/Samba && PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform DATASETS="$DS" ~/venvs/samba/bin/python -u \
   test/test_rgb_sodsam.py --num_thread 4 --testsavefold $PRED > $UP/samba_infer.log 2>&1) \
   || { tail -20 $UP/samba_infer.log; echo "SAMBA FAILED"; exit 4; }
mkdir -p ${PRED}_flat
for d in $DS; do ln -sfn $PRED/$d/Mamba ${PRED}_flat/$d; echo "$d samba preds $(ls $PRED/$d/Mamba | wc -l)"; done
$RUN scripts/run_sod.py --model samba --import-dir ${PRED}_flat --datasets $DS
$RUN scripts/run_sod.py --model selfreformer --datasets $DS
for m in samba selfreformer; do for d in $DS; do
  n=$(ls $SODSAM_OUT/$m/$d/sod | grep -c "\.png$" || true); t=$(n_ids $d)
  echo "$m $d sod maps $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done; done
$PY -I scripts/dec23_heldout_prepare.py --samba-root ~/samba/Samba --link-oof
# 2 SAM
for m in samba selfreformer; do
  $RUN scripts/run_sam.py --sod-model $m --prompt mask_zoom --save-probs --datasets $DS
  $RUN scripts/run_sam.py --sod-model $m --prompt mask_zoom_logit_box --datasets $DS
done
# 3 heads (eval only; --val-datasets MSOD writes MSOD maps under the new tag, cached embeddings exist for MSOD)
$RUN scripts/train_head.py --sod-model samba --prompt mask_zoom --eval-only ckpt/samba_hz.pt \
    --val-datasets MSOD --test-datasets $DS --tag samba_hz_ho
$RUN scripts/train_head.py --sod-model selfreformer --prompt mask_zoom --eval-only ckpt/selfreformer_hz.pt \
    --val-datasets MSOD --test-datasets $DS --tag selfreformer_hz_ho
for S in 0 1 2; do
  $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --eval-only results/head/samba_hz_oof_s$S.pt \
      --val-datasets MSOD --test-datasets $DS --tag samba_hz_oof_s${S}_ho
  $RUN scripts/train_head.py --sod-model samba_oof --prompt mask_zoom --sam-embed --embed-live \
      --eval-only results/head/samba_hz_oof_emb_s$S.pt --val-datasets MSOD --test-datasets $DS --tag samba_hz_oof_emb_s${S}_ho
done
# 4 adapted SAMs (eval only; maps of the test sets only, under the original tags in new dataset folders)
# check: the first run of each (no stored maps exist) also on all of DUTS-TE, whose F^max must match
# results/samft_ref/<tag>.json (the training-time result in code_dec9), checked by dec23_heldout_eval.py
for T in samba_oof_samft samba_oof_samft_s1 samba_oof_samft_s2; do
  X=""; [ $T = samba_oof_samft ] && X=DUTS-TE
  $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --eval-only --tag $T --test-datasets $DS $X
done
for S in 0 1 2; do
  X=""; [ $S = 0 ] && X=DUTS-TE
  $RUN scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR --lora-rank 8 --eval-only \
      --tag samba_oof_samft_lora_s$S --test-datasets $DS $X
done
cp results/head/*_ho.json results/samft/samba_oof_samft*.json $UP/ 2>/dev/null || true
df -h ~ | tail -1
echo "HOGPU_DONE $(TZ=UTC date +%H:%M) UTC"
