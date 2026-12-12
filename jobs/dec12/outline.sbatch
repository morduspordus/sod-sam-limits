#!/bin/bash
#SBATCH -J sod_outl
#SBATCH -p ALL -A vision_group --qos=normal
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu208,watgpu1008
#SBATCH -c 8 --mem=32G -t 1:55:00
#SBATCH --array=0-5
#SBATCH -o /u801/oveksler/sodsam/dec12_outl_%A_%a.log
# Dec 11 reviews, CPU only: review2.py records (results/review2/<tag>/, never the paper's records) for
#   task 0/1 samba/selfreformer, paper's prompt (tag p_dec, benchmarks only): the fine-tuned decoders (MSRA-B4K;
#            for Samba also out-of-fold DUTS-TR and its 3950-image subset) at 1/2. The head maps are local only, so
#            tag p (BF precision/recall, the head's three runs and their mean) runs locally.
#   task 2/3 samba/selfreformer, the +-10 prompt encoding (tag binary)
#   task 4/5 samba/selfreformer, the 2 logit(s) prompt encoding (tag logit)
# on the benchmarks and the tuning sets (thresholds chosen there). Then outline_report.sbatch runs dec12_outline.py.
source ~/sodsam/code_dec9/jobs/dec9/common.sh
grep -q "out-tag" scripts/review2.py && grep -q "bf_p" scripts/review_eval.py || { echo "old review2/review_eval (NFS lag?)"; exit 4; }
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer samba selfreformer samba selfreformer); SOD=${SODS[$T]}
case $T in
  0) ARGS="--prompt mask_zoom --out-tag p_dec --extra dec_b4k_s0=samba_samft dec_b4k_s1=samba_samft_s1 dec_b4k_s2=samba_samft_s2 dec_oof_s0=samba_oof_samft dec_oof_s1=samba_oof_samft_s1 dec_oof_s2=samba_oof_samft_s2 dec_sub_s0=samba_oof_sub3950_s0 dec_sub_s1=samba_oof_sub3950_s1 dec_sub_s2=samba_oof_sub3950_s2" ; TAG=p_dec ;;
  1) ARGS="--prompt mask_zoom --out-tag p_dec --extra dec_b4k_s0=selfreformer_samft dec_b4k_s1=selfreformer_samft_s1 dec_b4k_s2=selfreformer_samft_s2" ; TAG=p_dec ;;
  2|3) ARGS="--prompt mask_zoom_binary --out-tag binary" ; TAG=binary ;;
  4|5) ARGS="--prompt mask_zoom_logit --out-tag logit" ; TAG=logit ;;
esac
echo "job $SLURM_JOB_ID task $T host $(hostname) $(date +%H:%M) SOD=$SOD $ARGS"
SETS="$BENCH MSOD MSRA-B1K"; [ $T -le 1 ] && SETS="$BENCH"
$PY -I scripts/review2.py --sod-model $SOD $ARGS --datasets $SETS --workers 8
mkdir -p ~/sodsam/up/dec12
(cd results/review2 && tar cf ~/sodsam/up/dec12/review2_${TAG}_${SOD}.tar $TAG/${SOD}_*.pkl)
ls -la ~/sodsam/up/dec12/review2_${TAG}_${SOD}.tar
echo "OUTL_DONE $(date +%H:%M)"
