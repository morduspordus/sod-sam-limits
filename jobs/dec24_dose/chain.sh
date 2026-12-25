#!/bin/bash
# Dec 24 (review dec24e M5): submit the dose-response chain for one source: degrade -> per level sam -> tune -> eval.
#   bash jobs/dec24_dose/chain.sh sam|color
set -e
cd ~/sodsam/code_dec18
SRC=$1; B=$([ "$SRC" = sam ] && echo samba_obj || echo samba_col)
D=$(sbatch --parsable --export=ALL,SRC=$SRC jobs/dec24_dose/degrade.sbatch); echo "degrade $SRC $D"
for f in 050 150 200 250; do
  S=$(sbatch --parsable --dependency=afterok:$D --export=ALL,SOD=${B}_f$f jobs/dec24_dose/sam.sbatch)
  T=$(sbatch --parsable --dependency=afterok:$S --export=ALL,SOD=${B}_f$f jobs/dec24_dose/tune.sbatch)
  E=$(sbatch --parsable --dependency=afterok:$T --export=ALL,SOD=${B}_f$f jobs/dec24_dose/eval.sbatch)
  echo "${B}_f$f sam $S tune $T eval $E"
done
