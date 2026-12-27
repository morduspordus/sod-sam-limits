"""Dec 27 (reviews dec27 r3 M2): train VST++-T with the official RGB_VST code and its default recipe
(train_test_eval.py: Swin-T from swin_tiny_patch4_window7_224.pth, 224 px, batch 9, Adam lr 1e-4 (backbone 1e-5),
60000 steps, lr x 0.1 at 30000 and 45000) on one training set of scripts/vstt_prep.py (A, B or full).

The official Training.py is used unchanged. Three things are added around it: (i) ptflops and fvcore, imported by
Training.py but never used, are stubbed; (ii) collections.Iterable, used by RGB_VST/transforms.py and gone in Python 3.10,
is aliased to collections.abc.Iterable; (iii) the network constructor is wrapped to seed the run and to check that the
Swin-T weights were really loaded (Swin's loader uses strict=False). All of this is at module level, so the process that
torch.multiprocessing.spawn starts gets it too. The checkpoint is <out>/RGB_VST.pth.

  python -I scripts/vstt_train.py --set A --out ~/sodc/vstt/run_A --seed 0 --port 29511
"""
import collections
import collections.abc
import os
import sys
import types
from pathlib import Path

VST = Path.home() / "sodc" / "VST-plusplus" / "RGB_VST"
SWIN = Path.home() / "sodc" / "vstt" / "swin_tiny_patch4_window7_224.pth"
DATA = Path.home() / "sodc" / "vstt" / "data"

collections.Iterable = collections.abc.Iterable
for name, attrs in (("ptflops", ("get_model_complexity_info",)), ("fvcore", ()),
                    ("fvcore.nn", ("FlopCountAnalysis", "parameter_count_table"))):
    mod = types.ModuleType(name)
    for a in attrs:
        setattr(mod, a, None)
    sys.modules[name] = mod
sys.modules["fvcore"].nn = sys.modules["fvcore.nn"]
sys.path.insert(0, str(VST))

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import Training  # noqa: E402
from Models.ImageDepthNet import ImageDepthNet  # noqa: E402


def checked_net(args):
    seed = int(os.environ["VSTT_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = ImageDepthNet(args)
    src = torch.load(args.pretrained_model, map_location="cpu")["model"]
    bb = net.rgb_backbone.state_dict()
    same = [k for k, v in src.items() if k in bb and bb[k].shape == v.shape and torch.equal(bb[k].cpu(), v)]
    print(f"Swin-T weights: {len(same)} of {len(bb)} backbone tensors equal to {args.pretrained_model}", flush=True)
    assert len(same) > 100, "Swin-T weights not loaded"
    return net


Training.ImageDepthNet = checked_net


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["A", "B", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--train-steps", type=int, default=60000)
    a = ap.parse_args()
    out = Path(a.out)
    assert not (out / "RGB_VST.pth").exists(), f"exists {out / 'RGB_VST.pth'}"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)                                   # Training.py writes ./loss.txt
    os.environ["VSTT_SEED"] = str(a.seed)
    assert SWIN.exists() and (DATA / a.set / "DUTS-TR-Image").is_dir()
    s1, s2 = a.train_steps // 2, a.train_steps * 3 // 4
    args = types.SimpleNamespace(
        Training=True, init_method=f"tcp://127.0.0.1:{a.port}", data_root=str(DATA) + "/", train_steps=a.train_steps,
        img_size=224, pretrained_model=str(SWIN), lr_decay_gamma=0.1, lr=1e-4, epochs=200, batch_size=9,
        stepvalue1=s1, stepvalue2=s2, trainset=a.set, save_model_dir=str(out) + "/")
    print("args", vars(args), "gpus", torch.cuda.device_count(), flush=True)
    assert torch.cuda.device_count() == 1
    Training.train_net(num_gpus=1, args=args)
    assert (out / "RGB_VST.pth").exists(), "no checkpoint"
    print("VSTT_TRAIN_DONE", a.set, flush=True)


if __name__ == "__main__":
    main()
