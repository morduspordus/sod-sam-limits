# sourced by the dec17_nonsam jobs: the dec9 environment (sam2 venv on Ada, sam2_bw on watgpu1008), uploads to up/dec17_nonsam
source ~/sodsam/code_dec9/jobs/dec9/common.sh
UP3=~/sodsam/up/dec17_nonsam
mkdir -p $UP3
HIERA_W=~/sodsam/weights_nonsam/hiera_large_224.mae_in1k_ft_in1k/model.safetensors
HIERA_POS=~/sodsam/weights_nonsam/hiera_l_in1k_sam2pos.pt
# python: sam2 venv on Ada nodes, sam2_bw on watgpu1008 (Blackwell), chosen by host in dec9/common.sh
echo "python $PY ($(hostname)); /dev/shm: $(df -h /dev/shm | tail -1)"
shm=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9); [ "${shm:-0}" -ge 4 ] || echo "WARNING: only ${shm} GB free in /dev/shm"
echo "job $SLURM_JOB_ID ${SLURM_ARRAY_TASK_ID:+task $SLURM_ARRAY_TASK_ID }host $(hostname) start $(TZ=UTC date '+%m-%d %H:%M') UTC"
