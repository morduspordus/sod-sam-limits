#!/bin/bash
#SBATCH -J sod_permprep
#SBATCH -p ALL --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu1008,watgpu208
#SBATCH -c 32 --mem=64G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec21_permprep_%j.log
# Dec 21 (CVIU review, major 2): SAM's masks of another image (make_null_prompts.py --kind perm, the null of Table 4) for
# the out-of-fold Samba maps of DUTS-TR, the training set of the out-of-fold head (output/samba_oof/DUTS-TR/sam_null_perm,
# a new folder). Its selection and test sets (MSOD, MSRA-B1K, the benchmarks) are symlinks to output/samba, whose
# sam_null_perm folders (Dec 9) the vote's null used; they are only checked here, not rewritten. CPU only.
source ~/sodsam/code_dec18/jobs/dec21_vst/common.sh
O=$SODSAM_OUT/samba_oof/DUTS-TR/sam_null_perm
[ -e $O ] && { echo "exists $O"; exit 4; }
$PY -I scripts/make_null_prompts.py --sod-model samba_oof --kind perm --datasets DUTS-TR --workers 30
for d in DUTS-TR MSOD MSRA-B1K $BENCH; do
  n=$(ls $SODSAM_OUT/samba_oof/$d/sam_null_perm | grep -c "_3_p.png$" || true)
  t=$($PY -I -c "import sys; sys.path.insert(0, '.'); from sodsam import data; print(len(data.list_ids('$d')))")
  echo "$d sam_null_perm $n ids $t"; [ "$n" = "$t" ] || { echo "count mismatch"; exit 5; }
done
echo "PERMPREP_DONE $(TZ=UTC date +%H:%M) UTC"
