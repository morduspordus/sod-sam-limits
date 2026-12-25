#!/bin/bash
#SBATCH -J thur_colreg
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=48G -t 1:00:00
#SBATCH -o /u801/oveksler/sodsam/dec24_thur_colreg_%j.log
# Dec 24, THUR15K stage 3: the colour-region stand-ins of SAM's masks (scripts/dec24_colreg.py) from Samba's maps. CPU.
CODE=code_dec18 source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh
export CUDA_VISIBLE_DEVICES=-1
$RUN scripts/dec24_colreg.py --sod-model samba_oof --workers 30 --datasets $DS
n=$(ls $SODSAM_OUT/samba_oof/$DS/sam_colreg | grep -c "_3_p.png$" || true); t=$(n_ids $DS)
echo "colreg $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
echo "THUR_COLREG_DONE $(TZ=UTC date +%H:%M) UTC"
