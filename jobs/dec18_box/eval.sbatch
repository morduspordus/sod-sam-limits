#!/bin/bash
#SBATCH -J sod_b18eval
#SBATCH -p ALL --qos=normal --nice=100
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208,watgpu608,watgpu802,watgpu808,watgpu1008,watgpu208
#SBATCH -c 32 --mem=40G -t 1:59:00
#SBATCH -o /u801/oveksler/sodsam/dec18_eval_%A_%a.log
# Dec 18: vote and SAM's most confident mask for P1 / P2 against the SOD map and the paper's vote on the five benchmarks
# and SOC-Val, paired bootstrap (scripts/dec18_box_eval.py). Checks: the SOD map, the paper's vote and SAM's most
# confident mask reproduce Table 1 (results/bootstrap/table1_marks.json, eval_<sod>_zoom_naive.json) and Table
# suppl_soc (eval_<sod>_soc.json) to 1e-9, and the paper's gc-sod intervals and n (results/bootstrap). CPU only.
#   task 0/1 samba/selfreformer
source ~/sodsam/code_dec18/jobs/dec18_box/common.sh
export CUDA_VISIBLE_DEVICES=-1
T=$SLURM_ARRAY_TASK_ID
SODS=(samba selfreformer); SOD=${SODS[$T]}
echo "job ${SLURM_ARRAY_JOB_ID}_$T host $(hostname) $(TZ=UTC date +%H:%M) UTC SOD=$SOD"
PJ=$D9/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json
J1=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_box_linear_paper_binary_all.json
J2=results/tune2/${SOD}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_logit_box_linear_paper_binary_all.json
B=$D9/bootstrap/$SOD.json; S=$D9/bootstrap/soc_$SOD.json
for j in $PJ $J1 $J2 $B $S; do [ -s $j ] || { echo "missing $j"; exit 3; }; done
if [ $SOD = samba ]; then
  EXP="--expect DUTS-TE 0.9312541878930554 0.9385333426733536 0.9247961347154642
       --expect ECSSD 0.9650848863623969 0.9666962789054934 0.9595966528219233
       --expect DUT-OMRON 0.8623071236152392 0.8663143568790934 0.851951249614312
       --expect PASCAL-S 0.894021591319582 0.8961257358021522 0.8840331552990307
       --expect HKU-IS 0.9519835767448848 0.9540490873745934 0.93299199835946
       --expect SOC-Val 0.798110555487364 0.8030750382011992 0.7723897673332251"
else
  EXP="--expect DUTS-TE 0.9027455657953493 0.9234892247262587 0.9137925009189818
       --expect ECSSD 0.9426306451084825 0.9587685239776659 0.9529211459575933
       --expect DUT-OMRON 0.8070162933757078 0.8314752813555629 0.8248089473317451
       --expect PASCAL-S 0.8793539809077773 0.8927228500488692 0.8840541440638957
       --expect HKU-IS 0.9361038456039178 0.943782534365406 0.9277821263305025
       --expect SOC-Val 0.7524465266370617 0.777534522758192 0.7617944613843036"
fi
$PY -I scripts/dec18_box_eval.py --sod-model $SOD --paper $PJ \
    --variant P1=mask_zoom_box:$J1 P2=mask_zoom_logit_box:$J2 $EXP \
    --check-boot DUTS-TE=$B ECSSD=$B DUT-OMRON=$B PASCAL-S=$B HKU-IS=$B SOC-Val=$S --workers 32 --tag $SOD
cp results/dec18_boxprompt/eval_$SOD.json $UP/
echo "B18EVAL_DONE $(TZ=UTC date +%H:%M) UTC"
