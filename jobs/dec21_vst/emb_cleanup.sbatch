#!/bin/bash
#SBATCH -J sod_embcln
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 1 --mem=2G -t 0:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_embcln_%j.log
# Dec 21c (user approved): after the three null heads finished (afterok), delete the embedding cache that
# emb_cache.sbatch wrote (output/sam_embed/{DUTS-TR,MSOD,MSRA-B1K}, ~45 GB). Only after checking that every head json
# and bootstrap exists. Nothing else is touched.
set -e
O=~/sodsam/output/sam_embed
for t in 0 1 2; do
  [ -s ~/sodsam/up/dec21_vst/heads/samba_hz_oof_emb_perm_s${t}.json ] && [ -s ~/sodsam/up/dec21_vst/heads/samba_hz_oof_emb_perm_s${t}_boot.json ] \
    || { echo "head $t results missing, cache kept"; exit 4; }
done
df -h ~ | tail -1
for d in DUTS-TR MSOD MSRA-B1K; do [ -d $O/$d ] && rm -rf $O/$d && echo "deleted $O/$d"; done
rmdir $O 2>/dev/null && echo "removed empty $O" || ls $O
df -h ~ | tail -1
echo "EMBCLN_DONE $(TZ=UTC date +%H:%M) UTC"
