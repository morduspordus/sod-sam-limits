#!/bin/bash
#SBATCH -J thur_sod
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 6 --mem=48G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec24_thur_sod_%j.log
# Dec 24 (review dec24e M3), THUR15K stage 1: Samba's official test code (as dec23_heldout/gpu.sbatch step 1) and
# SelfReformer with run_sod.py; then samba_oof's link.
source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
gpu_check
$RUN prepare --samba-root ~/samba/Samba
echo "$DS ids $(n_ids $DS)"
PRED=/u801/oveksler/samba/preds_thur
[ -e $PRED ] && { echo "exists $PRED"; exit 3; }
(cd ~/samba/Samba && PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform DATASETS="$DS" ~/venvs/samba/bin/python -u    test/test_rgb_sodsam.py --num_thread 4 --testsavefold $PRED > $UP/samba_infer.log 2>&1)    || { tail -20 $UP/samba_infer.log; echo "SAMBA FAILED"; exit 4; }
mkdir -p ${PRED}_flat
ln -sfn $PRED/$DS/Mamba ${PRED}_flat/$DS; echo "samba preds $(ls $PRED/$DS/Mamba | wc -l)"
$RUN scripts/run_sod.py --model samba --import-dir ${PRED}_flat --datasets $DS
$RUN scripts/run_sod.py --model selfreformer --datasets $DS
for m in samba selfreformer; do
  n=$(ls $SODSAM_OUT/$m/$DS/sod | grep -c "\.png$" || true); t=$(n_ids $DS)
  echo "$m $DS sod maps $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
$RUN prepare --samba-root ~/samba/Samba --link-oof
echo "THUR_SOD_DONE $(TZ=UTC date +%H:%M) UTC"
