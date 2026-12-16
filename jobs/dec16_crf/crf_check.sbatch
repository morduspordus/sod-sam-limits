#!/bin/bash
#SBATCH -J sod_crf16chk
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 2:00:00
#SBATCH -o /u801/oveksler/sodsam/dec16_crfchk_%j.log
# Dec 16 (CVIU review): reproduce Table 1's dense CRF rows with the old tuned settings (tuning F and benchmark F^max,
# asserted within .001) before the 460-setting random search. CPU only; pydensecrf is in the iseg venv.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
PY=~/venvs/iseg/bin/python
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "job $SLURM_JOB_ID host $(hostname) $(TZ=UTC date +%H:%M) UTC"
$PY -I scripts/dec16_crf_search.py check --models selfreformer samba --workers 32
mkdir -p ~/sodsam/up/dec16_crf && cp results/dec16_crf/check_old.json ~/sodsam/up/dec16_crf/
echo "CRFCHK_DONE $(TZ=UTC date +%H:%M) UTC"
