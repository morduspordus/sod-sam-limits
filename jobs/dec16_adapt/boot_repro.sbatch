#!/bin/bash
#SBATCH -J sod_a16brep
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 6 --mem=24G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_brepro_%j.log
# Dec 16 review: the paired bootstrap of the out-of-fold DUTS-TR decoder (seed 0) recomputed from its saved maps with
# the command of oof_samft_eval.sbatch must equal the stored JSON exactly (Table S-oof). CPU only.
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
export CUDA_VISIBLE_DEVICES=-1
$PY scripts/bootstrap_ci.py --maps sod=samba:sod x=samba_oof_samft:sod --compare x-sod --datasets $BENCH SOC-Val \
    --tag repro_oof_samba_oof_samft --workers 4
$PY scripts/dec16_adapt.py check-boot results/bootstrap/repro_oof_samba_oof_samft.json \
    results/bootstrap/oof_samba_oof_samft.json
cp results/bootstrap/repro_oof_samba_oof_samft.json $UP2/
echo BREPRO_DONE
