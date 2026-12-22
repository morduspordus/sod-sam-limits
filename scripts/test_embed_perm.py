"""Test train_head.py --embed-perm with stubs: the embedding must come from perm[id] (with the same flip) when on,
and from id itself when off; predict_maps likewise."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "C:/Users/oveksler/Home/Projects/VS/sod_sam/scripts")
sys.path.insert(0, "C:/Users/oveksler/Home/Projects/VS/sod_sam")
import train_head as th

ids = [f"im{i}" for i in range(6)]
perm = {ids[i]: ids[(i + 1) % 6] for i in range(6)}
tmp = Path(tempfile.mkdtemp())
(tmp / "sam_null_perm").mkdir()
(tmp / "sam_null_perm" / "perm.json").write_text(json.dumps(perm))

th.data.run_dir = lambda m, ds, sub: tmp / sub
th.split_spec = lambda spec: (spec, ids)
th.pipeline.load_inputs = lambda m, ds, p, i: {"probs": [1], "gt": np.zeros((8, 8), bool), "sod": np.zeros((8, 8), np.uint8)}
th.features = lambda inp, size: np.zeros((8, size, size), np.float32)
code = {i: k for k, i in enumerate(ids)}
th.load_embed = lambda ds, i, flip=False: np.full((2,), code[i] * 10 + (1 if flip else 0), np.float32)
th.metrics.image_scores = lambda m, gt: {}
th.metrics.aggregate = lambda per: {"n": len(per)}

for on in (False, True):
    s = th.SodSamSet("samba_oof", "DUTS-TR", 4, True, list(range(8)), "null_perm", embed=True, embed_perm=on)
    for k in range(40):                                  # random flips
        _, _, id_, e = s[k % 6]
        val = int(e[0])
        src, flip = divmod(val, 10)
        want = perm[id_] if on else id_
        assert ids[src] == want, (on, id_, ids[src], want)
    print("dataset ok, embed_perm =", on)

# default argument (no embed_perm) is the old behaviour
s = th.SodSamSet("samba", "X", 4, False, list(range(8)), "mask_zoom", embed=True)
assert s.perm is None and int(s[0][3][0]) // 10 == 0

class Net(torch.nn.Module):
    emb = 256
    def __init__(self):
        super().__init__()
        self.seen = []
    def forward(self, x, e):
        self.seen.append(int(e[0, 0].item()))
        return torch.zeros(1, 1, 4, 4)

for on in (False, True):
    net = Net()
    th.predict_maps(net, "samba", "ECSSD", 4, "cpu", prompt="null_perm", embed_perm=on)
    got = [ids[v // 10] for v in net.seen]
    want = [perm[i] if on else i for i in ids]
    assert got == want and all(v % 10 == 0 for v in net.seen), (on, got, want)
    print("predict_maps ok, embed_perm =", on)

try:
    th.embed_perm_map("samba", "X", "mask_zoom")
    raise SystemExit("no assertion for a non-null prompt")
except AssertionError:
    print("guard ok: --embed-perm refuses a prompt other than null_perm")
print("all tests passed")
