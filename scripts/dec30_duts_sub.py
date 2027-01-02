"""Dec 30 night (CVIU review dec30b r01, M2): the symmetric control to the THUR15K follow-up (jobs/dec30/thurcv_v.sbatch).
There, SAM was adapted on 2517 or 2516 THUR15K images with the epoch selected on 600 held-out images of the same source,
while the paper's DUTS-TR decoders train on all of DUTS-TR and select on MSOD + MSRA-B1K. Here the same recipes are
adapted on a DUTS-TR subset of the same size with the epoch selected on 600 held-out DUTS-TR images, and tested on
THUR15K (all 6233 images, none seen), the five benchmarks, HRSOD-TE, UHRSD-TE and MSOD + MSRA-B1K. Inputs are the
out-of-fold Samba maps of DUTS-TR (sod model samba_oof), as for the paper's DUTS-TR decoders.

Registers, without editing sodsam/data.py:
  DUTS-TR-S    3117 images, np.random.default_rng(40).choice(data.list_ids("DUTS-TR"), 3117, replace=False), sorted
  DUTS-TR-Sv   600 of them, np.random.default_rng(41).choice(DUTS-TR-S, 600, replace=False), sorted (selects the epoch)
  DUTS-TR-St   the other 2517 (trains)
and THUR15K with its halves (scripts/dec30_thur_cv.py), then runs a pipeline script with them registered:
  python scripts/dec30_duts_sub.py check --link
  python scripts/dec30_duts_sub.py scripts/finetune_sam_decoder.py --sod-model samba_oof --train-dataset DUTS-TR-St ...
`check --link` makes OUT_ROOT/samba_oof/DUTS-TR-S{,v,t} symlinks to OUT_ROOT/samba_oof/DUTS-TR (so the subsets read
exactly the out-of-fold maps) and asserts: sizes 3117 / 600 / 2517, v and t disjoint with union S, S inside DUTS-TR,
the draw is the same in two calls, every id of S has an out-of-fold map and a GT of the same shape.
"""
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from sodsam import data  # noqa: E402
import dec30_thur_cv  # noqa: E402

PARENT = "DUTS-TR"
SUB = "DUTS-TR-S"
SIZE, NV, SEED = 3117, 600, 40
NAMES = (SUB, SUB + "v", SUB + "t")
SOD = "samba_oof"


def _wrap(orig):
    def list_ids(name):
        if name not in NAMES:
            return orig(name)
        s = sorted(np.random.default_rng(SEED).choice(orig(PARENT), SIZE, replace=False).tolist())
        if name == SUB:
            return s
        v = sorted(np.random.default_rng(SEED + 1).choice(s, NV, replace=False).tolist())
        return v if name == SUB + "v" else sorted(set(s) - set(v))
    return list_ids


def register():
    dec30_thur_cv.register()                    # THUR15K, its halves and nested parts (wraps data.list_ids once)
    for n in NAMES:
        data.DATASETS[n] = data.DATASETS[PARENT]
    if not getattr(data.list_ids, "_duts_sub", False):
        prev = data.list_ids
        data.list_ids = _wrap(prev)
        data.list_ids._duts_sub = True
        data.list_ids._nested = True            # keep dec30_thur_cv.register from wrapping again


def link():
    src = data.OUT_ROOT / SOD / PARENT
    assert (src / "sod").is_dir(), src
    for n in NAMES:
        dst = data.OUT_ROOT / SOD / n
        if dst.is_symlink() or dst.exists():
            assert os.path.realpath(dst) == os.path.realpath(src), (dst, os.path.realpath(dst), src)
        else:
            os.symlink(src, dst)
            print(f"linked {dst} -> {src}", flush=True)


def check():
    full = data.list_ids(PARENT)
    s, v, t = (data.list_ids(n) for n in NAMES)
    assert (len(s), len(v), len(t)) == (SIZE, NV, SIZE - NV), (len(s), len(v), len(t))
    assert set(s) <= set(full) and len(set(s)) == SIZE
    assert not set(v) & set(t) and sorted(set(v) | set(t)) == s
    assert (s, v, t) == tuple(data.list_ids(n) for n in NAMES)
    for n, ids in zip(NAMES, (s, v, t)):
        for i in (ids if n == SUB else ids[:5]):
            m = data.read_png(data.run_dir(SOD, n, "sod") / f"{i}.png")
            assert m.shape == data.load_gt(n, i).shape, (n, i, m.shape)
    print(f"{PARENT}: {len(full)} ids; {SUB} {len(s)} first {s[:3]}; v {len(v)} first {v[:3]}; t {len(t)}", flush=True)
    print("DUTSSUB_CHECK_OK", flush=True)


if __name__ == "__main__":
    register()
    if sys.argv[1] == "check":
        if "--link" in sys.argv:
            link()
        check()
    else:
        target = sys.argv[1]
        sys.argv = sys.argv[1:]
        runpy.run_path(target, run_name="__main__")
