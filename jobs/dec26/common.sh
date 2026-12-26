# sourced by the dec26 jobs (reviews dec26, items 1-4: the box prompt as a co-primary condition, validation thresholds,
# matched non-SAM learners, SOD measures). Code ~/sodsam/code_dec26 (the local repo, md5 checked at upload), the sam2
# venv, output root ~/sodsam/output, uploads to ~/sodsam/up/dec26.
export SAM2_ROOT=~/sodsam/sam2_repo SALIENCY_DATA=~/sodsam/data SODSAM_OUT=~/sodsam/output SELFREFORMER_ROOT=~/sodsam/selfreformer
unset SODSAM_BETA2
cd ~/sodsam/code_dec26
PY=~/venvs/sam2/bin/python
RUN="$PY scripts/dec24_thur_run.py"      # registers THUR15K and the 1k high-resolution sets
BENCH="DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS"
HELD="HRSOD-TE-1k UHRSD-TE-1k THUR15K"
VAL="MSOD MSRA-B1K"
P2=mask_zoom_logit_box
UP=~/sodsam/up/dec26
mkdir -p $UP
export TWIN_TAG=dec26
echo "job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} host $(hostname) start $(TZ=UTC date '+%m-%d %H:%M') UTC"
nvidia-smi -L 2>/dev/null || true
n_ids() {   # number of images of a dataset (held-out sets registered)
  $PY -I -c "import sys; sys.path[:0] = ['.', 'scripts']; import dec24_thur_run as t; t.register(); from sodsam import data; print(len(data.list_ids('$1')))"
}
count_sam() {   # $1 sod model, $2 dataset, $3 sam subdir, $4 1 = probabilities required; exits 3 if incomplete
  local n m p
  m=$(n_ids $2); n=$(ls $SODSAM_OUT/$1/$2/$3 2>/dev/null | grep -c "_3.png$" || true)
  p=$(ls $SODSAM_OUT/$1/$2/$3 2>/dev/null | grep -c "_3_p.png$" || true)
  echo "count $1 $2 $3 masks $n probs $p ids $m"
  [ "$n" -ge "$m" ] || { echo "incomplete masks $1 $2 $3"; exit 3; }
  [ "${4:-0}" = 0 ] || [ "$p" -ge "$m" ] || { echo "incomplete probs $1 $2 $3"; exit 3; }
}
