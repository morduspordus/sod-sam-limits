#!/bin/bash
#SBATCH -J d30_strat
#SBATCH -c 8 --mem=48G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec30_strata_%x_%j.log
# Dec 30 (CVIU review dec30a r03 item 7): THUR15K's 6233 images fall in five keyword categories, which an image-level
# bootstrap ignores. Repeats the THUR15K intervals with images resampled within each category (strata) and with the
# categories resampled (cluster), scripts/boot_weights.py; HRSOD-TE and UHRSD-TE keep their iid draws. CPU only.
#   PART=holm  the held-out Holm family (scripts/dec24_heldout_holm.py, code_dec23, as jobs/dec24_thur/holm.sbatch),
#              under F^max and at validation thresholds
#   PART=cv    the cross-source test's follow-up (scripts/dec30_thurcv_eval.py --thur-fold-suffix v, code_dec26)
# Each part first reruns iid into a new folder and requires byte-identical output to the stored json (regression check
# of the edited scripts), and never overwrites an existing result.
set -e
# identical bytes, or else identical structure, strings and ints and every float within 1e-9 (BLAS on another CPU type)
same() {
  cmp -s "$1" "$2" && { echo "BYTES_IDENTICAL $2"; return 0; }
  $PY -I - "$1" "$2" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def eq(x, y, path="$"):
    if isinstance(x, dict):
        assert isinstance(y, dict) and list(x) == list(y), (path, list(x), list(y))
        for k in x:
            eq(x[k], y[k], f"{path}.{k}")
    elif isinstance(x, list):
        assert isinstance(y, list) and len(x) == len(y), path
        for i, (u, v) in enumerate(zip(x, y)):
            eq(u, v, f"{path}[{i}]")
    elif isinstance(x, float) or isinstance(y, float):
        assert abs(x - y) <= 1e-9, (path, x, y)
    else:
        assert x == y, (path, x, y)
eq(a, b)
print("JSON_MATCH within 1e-9", sys.argv[2])
EOF
}
case "$PART" in
holm)
  source ~/sodsam/code_dec18/jobs/dec24_thur/common.sh            # cd code_dec23, PY, RUN (registers THUR15K)
  export CUDA_VISIBLE_DEVICES=-1
  H=results/dec24_heldout_holm
  for m in fmax ftune; do
    ref=$H/heldout_holm.json; [ $m = ftune ] && ref=$H/heldout_holm_ftune.json
    $RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers $SLURM_CPUS_PER_TASK \
        --measure $m --out-dir results/dec30_holm_iidcheck
    same results/dec30_holm_iidcheck/$(basename $ref) $ref
    echo "IID_REPRODUCED $m"
    for b in strata cluster; do
      out=$H/$(basename $ref .json)_$b.json
      [ -e $out ] && { echo "exists $out"; exit 4; }
      $RUN scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers $SLURM_CPUS_PER_TASK \
          --measure $m --boot $b
      [ -s $out ] || { echo "missing $out"; exit 4; }
      mkdir -p ~/sodsam/up/dec30; cp $out ~/sodsam/up/dec30/
    done
  done ;;
cv)
  source ~/sodsam/code_dec26/jobs/dec26/common.sh
  export CUDA_VISIBLE_DEVICES=-1
  R="$PY -I scripts/dec30_thur_cv.py scripts/dec30_thurcv_eval.py --workers $SLURM_CPUS_PER_TASK --thur-fold-suffix v"
  mkdir -p results/dec30_iidcheck
  $R --out results/dec30_iidcheck/thurcv_v.json
  same results/dec30_iidcheck/thurcv_v.json results/dec30/thurcv_v.json
  echo "IID_REPRODUCED cv"
  for b in strata cluster; do
    out=results/dec30/thurcv_v_$b.json
    [ -e $out ] && { echo "exists $out"; exit 4; }
    $R --boot $b --out $out
    mkdir -p ~/sodsam/up/dec30; cp $out ~/sodsam/up/dec30/
  done ;;
*) echo "PART=holm or PART=cv"; exit 4 ;;
esac
echo "STRATA_DONE $PART $(TZ=UTC date '+%m-%d %H:%M') UTC"
