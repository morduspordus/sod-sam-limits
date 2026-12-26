#!/bin/bash
#SBATCH -J d26_evalfix
#SBATCH -p VISION -A vision_group -q vision --gres=gpu:visiongpu:1 --constraint=ADA6000
#SBATCH --exclude=watgpu108,watgpu1101,watgpu308,watgpu408,watgpu1208
#SBATCH -c 4 --mem=32G -t 3:00:00
#SBATCH -o /u801/oveksler/sodsam/dec26_evalfix_%j.log
# Dec 26: evalonly.sbatch task 3, second half. The Dec 9 decoders adapted on MSRA-B4K with the paper's prompt
# (code_dec9/results/samft/samba_samft{,_s1,_s2}.pt) store the decoder's state dict itself, not finetune_sam_decoder.py's
# later {"dec": state} layout (seed 0 only; seeds 1-2 have it); wrapped here unchanged into <tag>_rv.pt, then evaluated on VAL and the benchmarks (their
# benchmark maps are not kept), each benchmark's F^max checked against the stored json (1e-3).
set -e
source ~/sodsam/code_dec26/jobs/dec26/common.sh
mkdir -p results/samft
for TAG in ${TAGS:-samba_samft samba_samft_s1 samba_samft_s2}; do
  $PY -I -c "
import torch
sd = torch.load('$HOME/sodsam/code_dec9/results/samft/$TAG.pt', map_location='cpu')
if 'dec' not in sd:
    assert any(k.startswith('transformer.') for k in sd), list(sd)[:5]
    sd = {'dec': sd}; print('wrapped')
assert set(sd) == {'dec'}, list(sd)
torch.save(sd, 'results/samft/${TAG}_rv.pt'); print(len(sd['dec']), 'decoder tensors')"
  $RUN scripts/finetune_sam_decoder.py --sod-model samba --tag ${TAG}_rv --eval-only --test-datasets $VAL $BENCH
  for d in $BENCH; do
    $PY -I -c "import json, sys; a=json.load(open('results/samft/${TAG}_rv.json'))['test']['$d']['Fmax']; b=json.load(open('$HOME/sodsam/code_dec9/results/samft/$TAG.json'))['test']['$d']['Fmax']; print('repro $d $TAG', a, b, a-b); sys.exit(0 if abs(a-b) < 1e-3 else 6)"
  done
  cp results/samft/${TAG}_rv.json $UP/
done
echo "EVALFIX_DONE $(TZ=UTC date '+%m-%d %H:%M') UTC"
