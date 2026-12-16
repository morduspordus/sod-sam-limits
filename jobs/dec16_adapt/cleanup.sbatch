#!/bin/bash
#SBATCH -J sod_a16cln
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 1 --mem=2G -t 0:30:00
#SBATCH -o /u801/oveksler/sodsam/dec16a_cleanup_%j.log
# Dec 16 review: after the three heads (afterok), delete the embedding cache written by embed.sbatch and the repro /
# smoke maps and state copies. Only files created by the dec16_adapt jobs.
source ~/sodsam/code_dec9/jobs/dec16_adapt/common.sh
for d in DUTS-TR MSOD MSRA-B1K; do rm -rf $SODSAM_OUT/sam_embed/$d; done
rmdir $SODSAM_OUT/sam_embed 2>/dev/null || ls $SODSAM_OUT/sam_embed
for t in repro_samba_oof_samft repro_samba_samft_lora_s1 repro_samba_hz_emb_s0 samba_oof_samft_lora_smoke \
         samba_hz_oof_emb_smoke; do rm -rf $SODSAM_OUT/$t; done
rm -f results/samft/repro_samba_oof_samft.pt results/samft/repro_samba_samft_lora_s1.pt
df -h ~ | tail -1
echo CLEANUP_DONE
