#!/bin/bash
#SBATCH -J sod_soc
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=32G -t 4:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9_soc_%j.log
# Dec 9 reviews (TPAMI W2): a benchmark untouched by the design, SOC (validation set, salient images), with
# every choice frozen: the SOD maps, SAM's zoom-in prompt, the paper's vote parameters (tuned on all 5167 tuning
# images) and the paper's fusion heads (first training run, applied with --eval-only), then paired bootstraps.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
gpu_check
$PY scripts/soc_prepare.py --src ~/sodsam/data/downloads/soc/SOC6K_Release/ValSet --name SOC-Val --samba-root ~/samba/Samba
# Samba maps with the official test script (Ada only: its kernels have no sm_120 build)
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
DATASETS="SOC-Val" ~/venvs/samba/bin/python -u test/test_rgb_sodsam.py --num_thread 4 --testsavefold /u801/oveksler/samba/preds_soc \
    > $UP/soc_samba_infer.log 2>&1 || { tail -20 $UP/soc_samba_infer.log; echo SAMBA FAILED; exit 4; }
cd ~/sodsam/code_dec9
mkdir -p /u801/oveksler/samba/preds_soc_flat
ln -sfn /u801/oveksler/samba/preds_soc/SOC-Val/Mamba /u801/oveksler/samba/preds_soc_flat/SOC-Val
$PY scripts/run_sod.py --model samba --import-dir /u801/oveksler/samba/preds_soc_flat --datasets SOC-Val 2> $UP/soc_import.err
$PY scripts/run_sod.py --model selfreformer --datasets SOC-Val 2> $UP/soc_selfreformer.err
for m in samba selfreformer; do
  echo "== $m $(ls $SODSAM_OUT/$m/SOC-Val/sod | wc -l) maps"
  $PY scripts/run_sam.py --sod-model $m --prompt mask_zoom --save-probs --datasets SOC-Val 2> $UP/soc_sam_$m.err
  J="v2:results/tune2/${m}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json"
  $PY scripts/fuse_eval.py --sod-model $m --prompt mask_zoom --methods sod sam_conf "$J" --datasets SOC-Val --tag ${m}_soc --workers 6
  $PY scripts/save_maps.py --sod-model $m --prompt mask_zoom --name gc_zoom --method "$J" --datasets SOC-Val --workers 6
  $PY scripts/train_head.py --sod-model $m --prompt mask_zoom --eval-only ckpt/${m}_hz.pt --val-datasets MSOD \
      --test-datasets SOC-Val --tag ${m}_hz_soc
  $PY scripts/bootstrap_ci.py --maps sod=$m:sod gc=$m:gc_zoom head=${m}_hz_soc:sod --compare gc-sod head-sod head-gc \
      --datasets SOC-Val --tag soc_$m --workers 6
  cp results/eval_${m}_soc.json results/head/${m}_hz_soc.json results/bootstrap/soc_$m.json $UP/
done
echo SOC_DONE
