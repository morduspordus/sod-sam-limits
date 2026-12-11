#!/bin/bash
#SBATCH -J sod_socempty
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 1:30:00
#SBATCH -o /u801/oveksler/sodsam/dec10_socempty_gpu_%j.log
# Dec 10 reviews (TPAMI minor 21): the frozen SOC pipeline of dec9/soc.sbatch on SOC-Val's 600 images WITHOUT a
# salient object (SOC-Empty) and, as a check, again on 40 of its salient images (SOC-ValChk), which must reproduce
# the stored SOC-Val maps. GPU steps only (Samba's official test code, SelfReformer, SAM 2.1 zoom-in prompt, the
# paper's first-run heads with --eval-only); the vote and the scoring run on ALL (soc_empty_cpu.sbatch).
# The datasets are registered by scripts/socempty_run.py (sodsam/data.py is not edited).
# SMOKE=1: SOC-ValChk only.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
DS="SOC-ValChk SOC-Empty"; [ "$SMOKE" = 1 ] && DS="SOC-ValChk"
RUN="$PY scripts/socempty_run.py"
$PY scripts/soc_empty_prepare.py --src ~/sodsam/data/downloads/soc/SOC6K_Release/ValSet --samba-root ~/samba/Samba
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
DATASETS="$DS" ~/venvs/samba/bin/python -u test/test_rgb_sodsam.py --num_thread 4 --testsavefold /u801/oveksler/samba/preds_socempty \
    > $UP/socempty_samba_infer.log 2>&1 || { tail -20 $UP/socempty_samba_infer.log; echo SAMBA FAILED; exit 4; }
cd ~/sodsam/code_dec9
mkdir -p /u801/oveksler/samba/preds_socempty_flat
for d in $DS; do ln -sfn /u801/oveksler/samba/preds_socempty/$d/Mamba /u801/oveksler/samba/preds_socempty_flat/$d; done
$RUN scripts/run_sod.py --model samba --import-dir /u801/oveksler/samba/preds_socempty_flat --datasets $DS 2> $UP/socempty_import.err
$RUN scripts/run_sod.py --model selfreformer --datasets $DS 2> $UP/socempty_selfreformer.err
for m in samba selfreformer; do
  for d in $DS; do echo "== $m $d $(ls $SODSAM_OUT/$m/$d/sod | wc -l) SOD maps"; done
  $RUN scripts/run_sam.py --sod-model $m --prompt mask_zoom --save-probs --datasets $DS 2> $UP/socempty_sam_$m.err
  $RUN scripts/train_head.py --sod-model $m --prompt mask_zoom --eval-only ckpt/${m}_hz.pt --val-datasets $DS \
      --test-datasets SOC-Val --tag ${m}_hz_socempty
done
echo SOCEMPTY_GPU_DONE
