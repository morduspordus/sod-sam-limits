#!/bin/bash
#SBATCH -J sod_socempty_cpu
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 8 --mem=32G -t 1:30:00
#SBATCH -o /u801/oveksler/sodsam/dec10_socempty_cpu_%j.log
# Dec 10 reviews (TPAMI minor 21), CPU part after soc_empty_gpu.sbatch: the paper's vote on SOC-Empty and SOC-ValChk,
# then the false-positive scoring and the reproduction checks (scripts/soc_empty_fp.py). SMOKE=1: scoring on 20
# images per set without the exact Fmax assertion.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
PY=~/venvs/sam2/bin/python
DS="SOC-ValChk SOC-Empty"; LIM=""; OUT=results/soc_empty/soc_empty_fp.json
if [ "$SMOKE" = 1 ]; then LIM="--limit 20"; OUT=results/soc_empty/soc_empty_fp_smoke.json; fi
RUN="$PY scripts/socempty_run.py"
for m in samba selfreformer; do
  J="v2:results/tune2/${m}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json"
  $RUN scripts/save_maps.py --sod-model $m --prompt mask_zoom --name gc_zoom --method "$J" --datasets $DS --workers 8
done
$RUN scripts/soc_empty_fp.py --workers 8 $LIM --out $OUT
mkdir -p $UP/dec10/soc_empty
cp $OUT results/head/samba_hz_socempty.json results/head/selfreformer_hz_socempty.json $UP/dec10/soc_empty/
echo SOCEMPTY_CPU_DONE
