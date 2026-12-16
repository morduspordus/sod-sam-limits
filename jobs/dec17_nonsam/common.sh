# sourced by the dec17_nonsam jobs: the dec9 environment (ADA6000 only: the sam2 venv), uploads to up/dec17_nonsam
source ~/sodsam/code_dec9/jobs/dec9/common.sh
UP3=~/sodsam/up/dec17_nonsam
mkdir -p $UP3
HIERA_W=~/sodsam/weights_nonsam/hiera_large_224.mae_in1k_ft_in1k/model.safetensors
HIERA_POS=~/sodsam/weights_nonsam/hiera_l_in1k_sam2pos.pt
echo "job $SLURM_JOB_ID ${SLURM_ARRAY_TASK_ID:+task $SLURM_ARRAY_TASK_ID }host $(hostname) start $(TZ=UTC date '+%m-%d %H:%M') UTC"
