#!/bin/bash
#SBATCH -J sod_tta
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000 --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=24G -t 6:00:00
#SBATCH -o /u801/oveksler/sodsam/dec9_tta_%j.log
# Dec 9 reviews: Samba test-time variants (flip, 384, 512) on the tuning sets and the benchmarks, imported as
# the SOD models samba_tta_<v>; then the TTA / ensemble baselines (tta_eval.py).
source ~/sodsam/code_dec9/jobs/dec9/common.sh
P=/u801/oveksler/samba/preds_tta
cd ~/samba/Samba
export PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform
cp ~/sodsam/code_dec9/scripts/samba_tta.py test/samba_tta.py
~/venvs/samba/bin/python -c "import torch; assert torch.cuda.is_available()" || exit 4
DATASETS="MSOD MSRA-B $BENCH" ~/venvs/samba/bin/python -u test/samba_tta.py --out $P --num_thread 4
cd ~/sodsam/code_dec9
for v in flip s384 s512; do
  if [ -d $P/$v/MSRA-B ]; then ln -sfn MSRA-B $P/$v/MSRA-B1K; ln -sfn MSRA-B $P/$v/MSRA-B4K; fi
  $PY scripts/run_sod.py --model samba_tta_$v --import-dir $P/$v --datasets $TUNE $BENCH 2> $UP/tta_import_$v.err \
    || { echo "IMPORT $v FAILED"; tail -5 $UP/tta_import_$v.err; }
done
for d in $TUNE $BENCH; do echo "$d $(for v in flip s384 s512; do ls $SODSAM_OUT/samba_tta_$v/$d/sod 2>/dev/null | wc -l; done | tr '\n' ' ')"; done
$PY scripts/tta_eval.py --sod-model samba --ensemble vstpp vscode mdsam --workers 4
cp results/tta_eval_samba.json $UP/
echo TTA_DONE
