#!/bin/bash
# Dec 24 (reviews dec24f): the dose-response chain for the boundary-agnostic errors: degrade -> per level sam -> tune -> eval.
set -e
cd ~/sodsam/code_dec18
B=samba_mor
D=$(sbatch --parsable --export=ALL,SRC=morph jobs/dec24_dose/degrade_morph.sbatch); echo "degrade morph $D"
for f in 050 100 150 200; do
  S=$(sbatch --parsable --dependency=afterok:$D --export=ALL,SOD=${B}_f$f jobs/dec24_dose/sam.sbatch)
  T=$(sbatch --parsable --dependency=afterok:$S --export=ALL,SOD=${B}_f$f jobs/dec24_dose/tune.sbatch)
  E=$(sbatch --parsable --dependency=afterok:$T --export=ALL,SOD=${B}_f$f jobs/dec24_dose/eval.sbatch)
  echo "${B}_f$f sam $S tune $T eval $E"
done
